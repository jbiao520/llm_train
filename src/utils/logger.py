"""
Training Logger

Utilities for logging training metrics and progress.
Supports both console and file logging, with optional WandB/TensorBoard integration.
"""

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch


class TrainingLogger:
    """
    Training logger for tracking metrics and progress.

    Features:
    - Console logging with colors
    - File logging
    - TensorBoard support
    - WandB support
    """

    def __init__(
        self,
        log_dir: str = "logs",
        name: str = "training",
        use_tensorboard: bool = False,
        use_wandb: bool = False,
        project_name: Optional[str] = None,
    ):
        """
        Initialize logger.

        Args:
            log_dir: Directory for log files
            name: Experiment name
            use_tensorboard: Enable TensorBoard logging
            use_wandb: Enable WandB logging
            project_name: WandB project name
        """
        self.name = name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Create log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"{name}_{timestamp}.log"

        # Initialize TensorBoard
        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_dir = self.log_dir / "tensorboard" / f"{name}_{timestamp}"
                self.writer = SummaryWriter(log_dir=str(tb_dir))
                print(f"TensorBoard enabled: {tb_dir}")
            except ImportError:
                print("TensorBoard not available, skipping")

        # Initialize WandB
        self.wandb = None
        if use_wandb:
            try:
                import wandb
                wandb.init(project=project_name, name=name)
                self.wandb = wandb
                print(f"WandB enabled: {project_name}")
            except ImportError:
                print("WandB not available, skipping")

        # Log initial info
        self.info(f"Logging to {self.log_file}")

    def _write(self, message: str):
        """Write message to file."""
        with open(self.log_file, "a") as f:
            f.write(message + "\n")

    def info(self, message: str):
        """Log info message."""
        print(message)
        self._write(message)

    def warning(self, message: str):
        """Log warning message."""
        msg = f"[WARNING] {message}"
        print(msg)
        self._write(msg)

    def error(self, message: str):
        """Log error message."""
        msg = f"[ERROR] {message}"
        print(msg, file=sys.stderr)
        self._write(msg)

    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: int,
        prefix: str = "",
    ):
        """
        Log metrics.

        Args:
            metrics: Dictionary of metric name -> value
            step: Training step
            prefix: Prefix for metric names
        """
        # Format message
        metric_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        msg = f"Step {step} | {prefix} {metric_str}"
        print(msg)
        self._write(msg)

        # Log to TensorBoard
        if self.writer is not None:
            for key, value in metrics.items():
                full_key = f"{prefix}/{key}" if prefix else key
                self.writer.add_scalar(full_key, value, step)

        # Log to WandB
        if self.wandb is not None:
            log_dict = {f"{prefix}/{k}" if prefix else k: v for k, v in metrics.items()}
            self.wandb.log(log_dict, step=step)

    def log_histogram(self, tag: str, values: torch.Tensor, step: int):
        """Log histogram of values."""
        if self.writer is not None:
            self.writer.add_histogram(tag, values, step)

    def log_text(self, tag: str, text: str, step: int):
        """Log text."""
        if self.writer is not None:
            self.writer.add_text(tag, text, step)

    def close(self):
        """Close logger and cleanup."""
        if self.writer is not None:
            self.writer.close()
        if self.wandb is not None:
            self.wandb.finish()


class MetricTracker:
    """
    Track running average of metrics.

    Useful for computing smooth metric averages over training steps.
    """

    def __init__(self):
        """Initialize metric tracker."""
        self.metrics = {}
        self.counts = {}

    def update(self, metrics: Dict[str, float]):
        """Update with new metrics."""
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0
            self.metrics[key] += value
            self.counts[key] += 1

    def get_average(self) -> Dict[str, float]:
        """Get average of all metrics."""
        return {
            key: self.metrics[key] / self.counts[key]
            for key in self.metrics
        }

    def reset(self):
        """Reset tracker."""
        self.metrics = {}
        self.counts = {}

    def __getitem__(self, key: str) -> float:
        """Get average for specific metric."""
        if key in self.metrics:
            return self.metrics[key] / self.counts[key]
        return 0.0
