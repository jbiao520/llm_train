"""
Early Stopping Utility

Early stopping prevents overfitting by stopping training when validation
performance stops improving.

Key concepts:
- Patience: Number of epochs to wait before stopping
- Min delta: Minimum change to qualify as improvement
- Mode: Minimize or maximize metric
"""

from typing import Optional


class EarlyStopping:
    """
    Early stopping handler.

    Monitors a metric and stops training when it stops improving.
    """

    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0,
        mode: str = "min",
        verbose: bool = True,
    ):
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            mode: "min" for loss-like metrics, "max" for accuracy-like
            verbose: Print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        # Initialize state
        self.best_value = None
        self.counter = 0
        self.should_stop = False

    def __call__(self, metric_value: float) -> bool:
        """
        Check if training should stop.

        Args:
            metric_value: Current metric value

        Returns:
            True if should stop, False otherwise
        """
        # Initialize best value on first call
        if self.best_value is None:
            self.best_value = metric_value
            return False

        # Check for improvement
        if self.mode == "min":
            improved = metric_value < (self.best_value - self.min_delta)
        else:
            improved = metric_value > (self.best_value + self.min_delta)

        if improved:
            # Reset counter and update best
            self.best_value = metric_value
            self.counter = 0
            if self.verbose:
                print(f"Metric improved to {metric_value:.4f}")
        else:
            # Increment counter
            self.counter += 1
            if self.verbose:
                print(f"No improvement for {self.counter}/{self.patience} epochs")

            # Check patience
            if self.counter >= self.patience:
                self.should_stop = True
                if self.verbose:
                    print("Early stopping triggered!")
                return True

        return False

    def reset(self):
        """Reset early stopping state."""
        self.best_value = None
        self.counter = 0
        self.should_stop = False


class GradientAccumulator:
    """
    Handle gradient accumulation for effective larger batch sizes.

    Instead of computing gradients on a large batch (which may not fit in memory),
    we accumulate gradients over multiple smaller batches.

    Example:
        batch_size = 4
        gradient_accumulation_steps = 4
        effective_batch_size = 4 * 4 = 16
    """

    def __init__(self, accumulation_steps: int):
        """
        Initialize gradient accumulator.

        Args:
            accumulation_steps: Number of steps to accumulate before optimizer step
        """
        self.accumulation_steps = accumulation_steps
        self.step = 0

    def should_step(self) -> bool:
        """
        Check if optimizer step should be performed.

        Returns:
            True if should step, False otherwise
        """
        self.step += 1
        return self.step % self.accumulation_steps == 0

    def reset(self):
        """Reset step counter."""
        self.step = 0


class LRWarmup:
    """
    Simple learning rate warmup.

    Gradually increases learning rate from 0 to target over warmup steps.
    """

    def __init__(self, optimizer, warmup_steps: int, initial_lr: float = 0.0):
        """
        Initialize warmup.

        Args:
            optimizer: Optimizer
            warmup_steps: Number of warmup steps
            initial_lr: Starting learning rate
        """
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.initial_lr = initial_lr
        self.target_lr = optimizer.param_groups[0]["lr"]
        self.step = 0

    def step(self):
        """Perform warmup step."""
        self.step += 1
        if self.step <= self.warmup_steps:
            # Linear warmup
            lr = self.initial_lr + (self.target_lr - self.initial_lr) * (self.step / self.warmup_steps)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

    def get_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]["lr"]
