# KVHalo Training

KVHalo is a lightweight super-resolution model that restores KV-cache accuracy lost during aggressive (2-bit) quantization. It sits between a quantized KV cache and the attention mechanism, upscaling degraded key/value vectors back toward their full-precision originals without recomputing them.

Inference system is located at [RA86-dev/KVHALO_Inference](https://github.com/RA86-dev/KVHALO_Inference)

## How it works

A frozen Mistral-7B teacher generates full-precision KV tensors for a target layer. Those tensors are synthetically degraded via simulated 2-bit quantization. KVHalo — a dual-stream HRM network — receives the corrupted KV pair and learns to predict the original via cosine-embedding loss.

At inference time KVHalo runs one cheap forward pass per attention step, recovering information that would otherwise be permanently discarded by the quantizer.

## Architecture

- **KVNet** — the student model. Two independent specialist streams (key stream and value stream), each built from an HRM (Hierarchical Recurrent Module) with a configurable number of recurrence steps (`t_steps`).
- **HRMBlock** — RMSNorm + RoPE multi-head attention + SwiGLU FFN with residual connections.
- **HRMInner** — dual-stream routing: a low-frequency state `z_L` and a high-frequency state `z_H` interact across recurrence steps.
- **Residual correction head** — the model predicts a small correction (`× 0.1` for keys, `× 0.02` for values) on top of the degraded input, keeping output magnitudes stable.

## Setup

```bash
pip install -r requirements.txt
```

A Hugging Face token with access to `mistralai/Mistral-7B-Instruct-v0.3` must be available in the environment (`HUGGING_FACE_HUB_TOKEN` or via `huggingface-cli login`).

Prepare your dataset as a flat `uint16` binary file using `convert.py`, then point `training_configuration.yaml` at it:

```bash
# JSONL (most common)
python convert.py data/fineweb.jsonl fineweb.bin

# Plain text, CSV, JSON array, or Parquet
python convert.py data/corpus.txt    fineweb.bin
python convert.py data/dataset.csv  fineweb.bin --field content
python convert.py data/dataset.parquet fineweb.bin  # requires pandas + pyarrow

# Use a different tokenizer
python convert.py data/fineweb.jsonl fineweb.bin --tokenizer gpt2
```

```yaml
dataset:
  dataset_location: fineweb.bin
```

## Configuration

All hyperparameters live in [`training_configuration.yaml`](training_configuration.yaml). `main.py` loads this file at startup — edit the YAML, not the Python source.

| Section | Key | Description |
|---|---|---|
| `model` | `d_model` | Hidden dimension of KVHalo |
| `model` | `n_heads` | Number of attention heads |
| `model` | `d_ff` | FFN intermediate dimension |
| `model` | `dropout` | Dropout rate |
| `model` | `teacher_dim` | KV dimension of the teacher (`n_kv_heads × head_dim`) |
| `model` | `t_steps` | HRM recurrence steps |
| `teacher` | `model_id` | Hugging Face model ID of the teacher |
| `teacher` | `target_layer` | Which transformer layer's KV cache to distil from |
| `dataset` | `dataset_location` | Path to the `.bin` token file |
| `dataset` | `chunk_size` | Sequence length per sample |
| `dataset` | `batch_size` | Training batch size |
| `training` | `total_steps` | Total gradient steps |
| `training` | `warmup_steps` | Linear LR warmup steps |
| `training` | `lr_max` | Peak learning rate |
| `training` | `lr_min` | Minimum learning rate (start and floor) |
| `training` | `checkpoint_save` | Save a checkpoint every N steps |
| `training` | `model_save_location` | Directory for checkpoint files |

## Training

```bash
python main.py
```

Metrics are logged to [Weights & Biases](https://wandb.ai) automatically. Checkpoints are written to `model_save_location` every `checkpoint_save` steps as `step_XXXXXX.pt` files containing model weights, optimizer state, scheduler state, and the current loss.

## File overview

| File | Purpose |
|---|---|
| `main.py` | Training loop, dataloader, W&B logging |
| `model.py` | KVNet, HRMBlock, HRMInner, RoPE, RMSNorm, SwiGLU |
| `training_utilies.py` | `WarmupCosineScheduler`, `LossSpikeDetector`, `simulate_2bit_quantization` |
| `convert.py` | Dataset converter — JSONL/JSON/TXT/CSV/Parquet → `.bin` |
| `training_configuration.yaml` | All hyperparameters — single source of truth |
| `requirements.txt` | Python dependencies |
