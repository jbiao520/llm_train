"""
Learning Rate Schedulers

Learning rate scheduling is crucial for training stability and convergence.
Common schedules:
- Linear warmup + constant
- Linear warmup + linear decay
- Linear warmup + cosine decay
- Polynomial decay

For LLM training, cosine annealing with warmup is a popular choice.
"""

import math
from typing import Optional

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Create a learning rate schedule with linear warmup and cosine annealing.

    The schedule:
    1. Linear warmup: lr increases from 0 to initial_lr over warmup_steps
    2. Cosine decay: lr decreases from initial_lr to 0 following cosine curve

    This is the schedule used in many LLM papers including GPT-3 and LLaMA.

    Args:
        optimizer: The optimizer to schedule
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total training steps
        num_cycles: Number of cosine cycles (0.5 = half cycle from peak to 0)
        last_epoch: Index of last epoch

    Returns:
        Learning rate scheduler
    """

    def lr_lambda(current_step: int):
        """
        Compute learning rate multiplier for current step.

        Args:
            current_step: Current training step

        Returns:
            Learning rate multiplier
        """
        if current_step < num_warmup_steps:
            # Linear warmup: increase from 0 to 1
            return float(current_step) / float(max(1, num_warmup_steps))

        # Cosine decay
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )

        # Cosine decay: decreases from 1 to 0
        # Using max(0.0, 0.5 * (1.0 + math.cos(math.pi * num_cycles * progress)))
        # This gives cosine curve from 1 to 0
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * num_cycles * progress)))

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_linear_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Create a schedule with linear warmup and linear decay.

    Args:
        optimizer: The optimizer to schedule
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total training steps
        last_epoch: Index of last epoch

    Returns:
        Learning rate scheduler
    """

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))

        # Linear decay
        return max(
            0.0,
            float(num_training_steps - current_step) / float(
                max(1, num_training_steps - num_warmup_steps)
            ),
        )

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_polynomial_decay_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    lr_end: float = 1e-7,
    power: float = 1.0,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Create a schedule with linear warmup and polynomial decay.

    The polynomial decay is:
        lr = lr_end + (lr_start - lr_end) * (1 - t/T)^power

    Args:
        optimizer: The optimizer to schedule
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total training steps
        lr_end: Final learning rate
        power: Polynomial power
        last_epoch: Index of last epoch

    Returns:
        Learning rate scheduler
    """

    lr_init = optimizer.param_groups[0]["lr"]

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))

        # Polynomial decay
        decay_steps = num_training_steps - num_warmup_steps
        step = current_step - num_warmup_steps
        fraction = (1 - step / decay_steps) ** power
        return lr_end + (lr_init - lr_end) * fraction

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_constant_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Create a schedule with warmup then constant learning rate.

    Args:
        optimizer: The optimizer to schedule
        num_warmup_steps: Number of warmup steps
        last_epoch: Index of last epoch

    Returns:
        Learning rate scheduler
    """

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))
        # Constant after warmup
        return 1.0

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_scheduler(
    name: str,
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    **kwargs,
) -> LambdaLR:
    """
    Factory function to get learning rate scheduler by name.

    Args:
        name: Scheduler name ("cosine", "linear", "polynomial", "constant")
        optimizer: Optimizer
        num_warmup_steps: Warmup steps
        num_training_steps: Total training steps
        **kwargs: Additional arguments for specific schedulers

    Returns:
        Learning rate scheduler
    """
    name = name.lower()

    if name == "cosine":
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps,
            num_training_steps,
            num_cycles=kwargs.get("num_cycles", 0.5),
        )
    elif name == "linear":
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps,
            num_training_steps,
        )
    elif name == "polynomial":
        return get_polynomial_decay_schedule_with_warmup(
            optimizer,
            num_warmup_steps,
            num_training_steps,
            lr_end=kwargs.get("lr_end", 1e-7),
            power=kwargs.get("power", 1.0),
        )
    elif name == "constant":
        return get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps,
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}")
