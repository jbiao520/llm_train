"""
Checkpoint Management

Functions for saving and loading model checkpoints.
Checkpoints include:
- Model state dict
- Optimizer state dict
- Scheduler state dict
- Training metadata (epoch, step, metrics)
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any = None,
    epoch: int = 0,
    step: int = 0,
    metrics: Optional[Dict[str, float]] = None,
    checkpoint_dir: str = "checkpoints",
    name: str = "checkpoint",
) -> str:
    """
    Save training checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Scheduler state (optional)
        epoch: Current epoch
        step: Current step
        metrics: Training metrics
        checkpoint_dir: Directory to save
        name: Checkpoint name

    Returns:
        Path to saved checkpoint
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Create checkpoint dictionary
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
    }

    # Add scheduler state if provided
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    # Add metrics if provided
    if metrics is not None:
        checkpoint["metrics"] = metrics

    # Save checkpoint file
    checkpoint_path = checkpoint_dir / f"{name}_step{step}.pt"
    torch.save(checkpoint, checkpoint_path)

    # Save metadata as JSON
    metadata = {
        "epoch": epoch,
        "step": step,
        "metrics": metrics or {},
    }
    metadata_path = checkpoint_dir / f"{name}_step{step}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Update latest symlink
    latest_path = checkpoint_dir / f"{name}_latest.pt"
    if latest_path.exists():
        latest_path.unlink()
    torch.save(checkpoint, latest_path)

    print(f"Saved checkpoint to {checkpoint_path}")
    return str(checkpoint_path)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Any = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Load training checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
        device: Device to load to

    Returns:
        Dictionary with checkpoint metadata
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Load model state
    model.load_state_dict(checkpoint["model_state_dict"])

    # Load optimizer state
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Load scheduler state
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    # Return metadata
    return {
        "epoch": checkpoint.get("epoch", 0),
        "step": checkpoint.get("step", 0),
        "metrics": checkpoint.get("metrics", {}),
    }


def save_model_only(
    model: nn.Module,
    output_path: str,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save model only (no optimizer/scheduler state).

    This creates a smaller checkpoint suitable for:
    - Final model export
    - Sharing model weights
    - Loading for inference

    Args:
        model: Model to save
        output_path: Output file path
        config: Model configuration to save with checkpoint
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
    }

    if config is not None:
        checkpoint["config"] = config

    torch.save(checkpoint, output_path)
    print(f"Saved model to {output_path}")


def load_model_only(
    model: nn.Module,
    checkpoint_path: str,
    device: str = "cuda",
) -> Optional[Dict[str, Any]]:
    """
    Load model weights only (without optimizer/scheduler).

    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint
        device: Device to load to

    Returns:
        Configuration if saved with checkpoint
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    return checkpoint.get("config")


def find_latest_checkpoint(checkpoint_dir: str, name: str = "checkpoint") -> Optional[str]:
    """
    Find the latest checkpoint in directory.

    Args:
        checkpoint_dir: Directory to search
        name: Checkpoint name prefix

    Returns:
        Path to latest checkpoint or None
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None

    # Look for latest checkpoint
    latest = checkpoint_dir / f"{name}_latest.pt"
    if latest.exists():
        return str(latest)

    # Otherwise find by step number
    checkpoints = list(checkpoint_dir.glob(f"{name}_step*.pt"))
    if not checkpoints:
        return None

    # Extract step numbers and find max
    def get_step(p: Path) -> int:
        try:
            # Extract from "name_step123.pt"
            return int(p.stem.split("step")[1])
        except (IndexError, ValueError):
            return -1

    latest_checkpoint = max(checkpoints, key=get_step)
    return str(latest_checkpoint)
