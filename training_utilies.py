"""
Learning Rate Scheduler Utilities, Spike Detection, and Quantization.
"""
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

class WarmupCosineScheduler:
    """
    Learning rate scheduler with linear warmup followed by cosine annealing.
    """
    def __init__(self, optimizer, lr_max, lr_min, warmup_steps, total_steps):
        self.optimizer = optimizer
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.current_step = 0

    def get_lr(self) -> float:
        """Compute current learning rate."""
        if self.current_step <= self.warmup_steps:
            # Linear warmup from lr_min to lr_max
            lr = self.lr_min + (self.lr_max - self.lr_min) * (self.current_step / self.warmup_steps)
        else:
            # Cosine annealing from lr_max to lr_min
            remaining_steps = self.total_steps - self.warmup_steps
            cosine_step = self.current_step - self.warmup_steps
            cos_val = torch.cos(torch.tensor(cosine_step / remaining_steps * torch.pi))
            lr = self.lr_min + (self.lr_max - self.lr_min) * 0.5 * (1 + cos_val)
        return lr.item() if isinstance(lr, torch.Tensor) else lr

    def step(self) -> None:
        """Advance one step and update optimizer LR."""
        self.current_step += 1
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return self

    def state_dict(self) -> dict:
        """Return scheduler state for checkpoint saving."""
        return {"current_step": self.current_step}

    def load_state_dict(self, state: dict) -> None:
        """Restore scheduler state from checkpoint."""
        self.current_step = state.get("current_step", 0)


class LossSpikeDetector:
    """
    Detects loss spikes during training — sudden large increases in loss.
    """
    def __init__(self, spike_threshold: float = 3.0, window_size: int = 5):
        """
        Args:
            spike_threshold: Loss must exceed this multiple of window average to be a spike
            window_size: Number of recent losses to compute average
        """
        self.spike_threshold = spike_threshold
        self.window_size = window_size
        self.loss_history = []
        self.spike_count = 0
        self.last_spike_step = 0

    def record_loss(self, loss: float, step: int) -> dict:
        """Record a loss value and check for spike."""
        self.loss_history.append(loss)

        if len(self.loss_history) >= self.window_size:
            # Compute window average
            window_losses = self.loss_history[-self.window_size:]
            avg_loss = sum(window_losses) / len(window_losses)

            # Check if current loss is a spike
            if loss > avg_loss * self.spike_threshold and avg_loss > 0:
                self.spike_count += 1
                self.last_spike_step = step
                return {
                    "is_spike": True,
                    "warning": f"⚠️ Loss spike detected at step {step}: {loss:.4f} vs window avg {avg_loss:.4f} (ratio {loss/avg_loss:.2f})"
                }

        return {"is_spike": False, "warning": None}

    def get_stats(self) -> dict:
        """Return spike detection statistics."""
        recent_window = self.loss_history[-self.window_size:] if len(self.loss_history) >= self.window_size else self.loss_history
        recent_avg = sum(recent_window) / len(recent_window) if len(recent_window) > 0 else 0.0
        return {
            "spike_count": self.spike_count,
            "last_spike_step": self.last_spike_step,
            "loss_history_len": len(self.loss_history),
            "recent_avg": recent_avg
        }

    def reset(self) -> None:
        """Reset loss history and spike count."""
        self.loss_history = []
        self.spike_count = 0
        self.last_spike_step = 0


def simulate_2bit_quantization(tensor):
    """
    Simulates the heavy information loss of 2-bit quantization for training.
    We convert the continuous vectors into a 4-step staircase to train KVHalo to denoise it.
    """
    min_val, max_val = tensor.min(), tensor.max()
    normalized = (tensor - min_val) / (max_val - min_val + 1e-5)
    
    # 2-bit allows exactly 4 values (0, 1, 2, 3)
    quantized_2bit = torch.round(normalized * 3.0) / 3.0 
    
    # Scale back up to original magnitude space
    return (quantized_2bit * (max_val - min_val)) + min_val