"""
Gradient Utilities

Functions for gradient computation, clipping, and management.
"""

from typing import Iterable, Optional

import torch
from torch import nn


def clip_grad_norm_(
    parameters: Iterable[nn.Parameter],
    max_norm: float,
    norm_type: float = 2.0,
) -> torch.Tensor:
    """
    Clip the gradient norm of parameters.

    This is important for training stability:
    - Prevents exploding gradients
    - Helps with gradient descent stability
    - Common values: max_norm=1.0 or max_norm=0.5

    Args:
        parameters: Model parameters
        max_norm: Maximum norm value
        norm_type: Type of norm (1.0, 2.0, or 'inf')

    Returns:
        Total gradient norm before clipping
    """
    return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type)


def clip_grad_value_(
    parameters: Iterable[nn.Parameter],
    clip_value: float,
) -> None:
    """
    Clip gradient values element-wise.

    This is less common than norm clipping but can be useful
    for preventing very large individual gradients.

    Args:
        parameters: Model parameters
        clip_value: Maximum absolute value
    """
    torch.nn.utils.clip_grad_value_(parameters, clip_value)


def compute_grad_norm(parameters: Iterable[nn.Parameter], norm_type: float = 2.0) -> float:
    """
    Compute gradient norm without modifying gradients.

    Useful for logging and monitoring.

    Args:
        parameters: Model parameters
        norm_type: Type of norm

    Returns:
        Gradient norm value
    """
    parameters = list(parameters)
    total_norm = 0.0

    for p in parameters:
        if p.grad is not None:
            param_norm = p.grad.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type

    total_norm = total_norm ** (1.0 / norm_type)
    return total_norm


def zero_nan_gradients(parameters: Iterable[nn.Parameter]) -> None:
    """
    Zero out NaN gradients.

    This can help recover from numerical instability.

    Args:
        parameters: Model parameters
    """
    for p in parameters:
        if p.grad is not None:
            p.grad.data.nan_to_num_(nan=0.0)


def set_requires_grad(model: nn.Module, requires_grad: bool) -> None:
    """
    Set requires_grad for all parameters in model.

    Useful for freezing layers or enabling/disabling gradients.

    Args:
        model: Model
        requires_grad: Whether to require gradients
    """
    for param in model.parameters():
        param.requires_grad = requires_grad


def freeze_embeddings(model: nn.Module) -> None:
    """
    Freeze embedding layer.

    Args:
        model: Model with embedding layer
    """
    if hasattr(model, "embed_tokens"):
        for param in model.embed_tokens.parameters():
            param.requires_grad = False
    elif hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        for param in model.transformer.wte.parameters():
            param.requires_grad = False


def unfreeze_model(model: nn.Module) -> None:
    """
    Unfreeze all parameters.

    Args:
        model: Model
    """
    for param in model.parameters():
        param.requires_grad = True
