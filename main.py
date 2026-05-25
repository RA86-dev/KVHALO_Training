import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoModelForCausalLM, AutoTokenizer
from model import KVNet
from training_utilies import WarmupCosineScheduler, LossSpikeDetector, simulate_2bit_quantization
import wandb
import numpy as np
from transformers import DynamicCache
import os
import yaml

with open("training_configuration.yaml", "r") as f:
    yaml_cfg = yaml.safe_load(f)

CONFIG = {
    # Model architecture
    "d_model":      yaml_cfg["model"]["d_model"],
    "n_heads":      yaml_cfg["model"]["n_heads"],
    "d_ff":         yaml_cfg["model"]["d_ff"],
    "dropout":      yaml_cfg["model"]["dropout"],
    "teacher_dim":  yaml_cfg["model"]["teacher_dim"],
    "t_steps":      yaml_cfg["model"]["t_steps"],
    "teacher_id":   yaml_cfg["teacher"]["model_id"],
    "target_layer": yaml_cfg["teacher"]["target_layer"],
    "chunk_size":   yaml_cfg["dataset"]["chunk_size"],
    "batch_size":   yaml_cfg["dataset"]["batch_size"],
    "total_steps":  yaml_cfg["training"]["total_steps"],
    "warmup_steps": yaml_cfg["training"]["warmup_steps"],
    "lr_max":       yaml_cfg["training"]["lr_max"],
    "lr_min":       yaml_cfg["training"]["lr_min"],
}

BIN_PATH           = yaml_cfg["dataset"]["dataset_location"]
CHECKPOINT_DIR     = yaml_cfg["training"]["model_save_location"]
CHECKPOINT_INTERVAL = yaml_cfg["training"]["checkpoint_save"]

# =====================================================================
# THE BINARY DATALOADER
# =====================================================================
def create_bin_dataloader(bin_path, batch_size, chunk_size, device):
    """
    Reads a local .bin file using memory mapping.
    Yields perfectly shaped batches directly to the GPU.
    """
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"❌ Cannot find {bin_path}! Check your file path.")

    data = np.memmap(bin_path, dtype=np.uint16, mode='r')

    total_tokens = len(data)
    tokens_per_batch = batch_size * chunk_size
    num_batches = total_tokens // tokens_per_batch

    print(f"📦 Successfully mounted {bin_path}!")
    print(f"📊 Total Tokens: {total_tokens:,} | Total Batches: {num_batches:,}")

    for i in range(num_batches):
        start_idx = i * tokens_per_batch
        end_idx = start_idx + tokens_per_batch

        batch_np = data[start_idx:end_idx].reshape((batch_size, chunk_size))
        batch_tensor = torch.tensor(batch_np.astype(np.int64), dtype=torch.long, device=device)

        yield batch_tensor


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize W&B at the start of the script
wandb.init(
    config=CONFIG,
    name=f"run-{np.datetime64('now').astype(str).replace('-','_').replace(':','')}"
)

def train_kv_upscaler():
    print("🚀 Booting KV Upscale Training Engine...")

    # 1. Load Base Components
    print("📖 Loading Mistral-7B Teacher...")
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["teacher_id"])
    teacher = AutoModelForCausalLM.from_pretrained(
        CONFIG["teacher_id"], torch_dtype=torch.bfloat16, device_map="auto"
    )
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    print("🍬 Loading Project KVHalo HRM Backbone...")
    KVHalo = KVNet(CONFIG).to(device)

    optimizer = optim.AdamW(KVHalo.parameters(), lr=CONFIG["lr_min"])
    criterion = nn.CosineEmbeddingLoss()

    scheduler = WarmupCosineScheduler(
        optimizer=optimizer, lr_max=CONFIG["lr_max"], lr_min=CONFIG["lr_min"],
        warmup_steps=CONFIG["warmup_steps"], total_steps=CONFIG["total_steps"]
    )
    spike_detector = LossSpikeDetector(spike_threshold=2.5, window_size=10)

    dataloader = create_bin_dataloader(
        bin_path=BIN_PATH,
        batch_size=CONFIG["batch_size"],
        chunk_size=CONFIG["chunk_size"],
        device=device
    )

    rolling_kv_cache = None

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    print("🔥 Firing up the super-resolution training loop...")
    for step, batch in enumerate(dataloader):
        optimizer.zero_grad()


        if step > 0 and step % 10 == 0 and rolling_kv_cache is not None:
            detached_tuple = tuple(
                (layer[0].detach(), layer[1].detach()) for layer in rolling_kv_cache
            )
            rolling_kv_cache = DynamicCache()
            rolling_kv_cache.key_cache = [layer[0] for layer in detached_tuple]
            rolling_kv_cache.value_cache = [layer[1] for layer in detached_tuple]

            if step % 100 == 0:
                print(f"🧹 [Step {step}] KV Cache memory graph purged!")


        with torch.no_grad():
            outputs = teacher(batch, past_key_values=rolling_kv_cache, use_cache=True)
            rolling_kv_cache = outputs.past_key_values

            cache_list = list(rolling_kv_cache)

            raw_keys   = cache_list[CONFIG["target_layer"]][0].to(torch.float32)
            raw_values = cache_list[CONFIG["target_layer"]][1].to(torch.float32)

            # 4D [batch, n_kv_heads, seq, head_dim] → 3D [batch, seq, teacher_dim]
            b, n_kv, s, hd = raw_keys.shape
            true_keys   = raw_keys.transpose(1, 2).reshape(b, s, n_kv * hd)
            true_values = raw_values.transpose(1, 2).reshape(b, s, n_kv * hd)

            lossy_keys    = simulate_2bit_quantization(true_keys)
            lossy_values  = simulate_2bit_quantization(true_values)
            lossy_kv_concat = torch.cat([lossy_keys, lossy_values], dim=-1)


        KVHalo_output = KVHalo(lossy_kv_concat)
        upscaled_kv = KVHalo_output["predicted_states"]
        pred_keys, pred_values = upscaled_kv.chunk(2, dim=-1)


        num_vectors  = pred_keys.shape[0] * pred_keys.shape[1]
        target_ones  = torch.ones(num_vectors).to(device)

        loss_k = criterion(pred_keys.view(-1, CONFIG["teacher_dim"]),  true_keys.view(-1, CONFIG["teacher_dim"]),  target_ones)
        loss_v = criterion(pred_values.view(-1, CONFIG["teacher_dim"]), true_values.view(-1, CONFIG["teacher_dim"]), target_ones)

        total_loss = loss_k + loss_v

        # --- E. Backprop & Schedulers ---
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        # --- F. Telemetry & Spike Detection ---
        spike_info = spike_detector.record_loss(total_loss.item(), step)
        if spike_info["is_spike"]:
            print(f"\n{spike_info['warning']}\n")

        # ------------------------------------------------------
        # WANDB LOGGING
        # ------------------------------------------------------
        if step <= 10 or step % 5 == 0 or step == CONFIG["total_steps"] - 1:
            current_lr = scheduler.get_lr()
            log_data = {
                "train/total_loss":           total_loss.item(),
                "train/key_loss":             loss_k.item(),
                "train/value_loss":           loss_v.item(),
                "hyperparameters/learning_rate": current_lr,
            }
            wandb.log(log_data, step=step)
            print(f"Batch {step:05d} | Loss: {total_loss.item():.4f} | LR: {current_lr:.2e}")

        if step > 0 and step % CHECKPOINT_INTERVAL == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"step_{step:06d}.pt")
            torch.save({
                "step":                step,
                "model_state_dict":    KVHalo.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "loss":                total_loss.item(),
            }, ckpt_path)
            print(f"💾 Checkpoint saved → {ckpt_path}")

if __name__ == "__main__":
    try:
        train_kv_upscaler()
    finally:
        wandb.finish()
        print("\n✅ Training finished and all metrics synced to Weights & Biases.")
