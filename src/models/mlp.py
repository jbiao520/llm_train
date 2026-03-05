"""
Feed-Forward Network (FFN) for GPT

This module implements the position-wise feed-forward network (FFN) used
in each transformer block.

The FFN typically consists of two linear transformations with a non-linearity:
    FFN(x) = GELU(W1 * x + b1) * W2 + b2

This is also known as "Gated Linear Units" (GLU) variant used in GPT.
The intermediate dimension is typically 4x the hidden size.

Key design choices:
- GELU activation (Gaussian Error Linear Unit) - used in GPT-2/3
- Residual connection (handled in transformer block)
- Dropout for regularization
"""

import math

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Architecture:
        Input (hidden_size)
            -> Linear (hidden_size -> intermediate_size)
            -> GELU
            -> Linear (intermediate_size -> hidden_size)
            -> Dropout
        Output (hidden_size)

    The name "GELU" comes from "Gaussian Error Linear Unit", which is a
    smooth, non-linear activation function that approximates:

        GELU(x) = x * Phi(x)
        where Phi is the cumulative distribution function of standard normal

    GELU is computed as: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """

    def __init__(self, config):
        super().__init__()
        # Store config
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        # First linear layer: expand from hidden to intermediate
        # In GPT-2, this projects to 4x hidden_size
        self.c_fc = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)

        # Second linear layer: compress from intermediate back to hidden
        self.c_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)

        # Dropout for regularization
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the MLP.

        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)

        Returns:
            Output tensor of shape (batch, seq_len, hidden_size)
        """
        # Expand: (batch, seq_len, hidden_size) -> (batch, seq_len, intermediate_size)
        x = self.c_fc(x)

        # Apply GELU activation
        # GELU(x) ≈ 0.5x(1+tanh(√(2/π)(x+0.044715x³)))
        # This is a smooth approximation that works better than ReLU for NN
        x = nn.functional.gelu(x, approximate="tanh")

        # Project back: (batch, seq_len, intermediate_size) -> (batch, seq_len, hidden_size)
        x = self.c_proj(x)

        # Apply dropout
        x = self.dropout(x)

        return x


class GELU(nn.Module):
    """
    GELU Activation Function.

    This is the activation function used in GPT-2 and many modern transformers.
    It provides smoother gradients than ReLU and has been shown to improve performance.

    The approximate version (used here) is:
        GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

    This approximation avoids the expensive error function (erf) computation.
    """

    def __init__(self, approximate: str = "tanh"):
        super().__init__()
        self.approximate = approximate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply GELU activation.

        Args:
            x: Input tensor

        Returns:
            Activated tensor
        """
        return nn.functional.gelu(x, approximate=self.approximate)


class SwiGLU(nn.Module):
    """
    SwiGLU Activation (used in LLaMA and modern architectures).

    SwiGLU is a variant of GLU (Gated Linear Unit) that uses SiLU (Sigmoid Linear Unit)
    as the activation function.

    GLU(x) = SiLU(x ⊙ W) ⊙ V  (element-wise product after projection)

    This has been shown to improve performance in large language models.
    """

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        # Three projections for SwiGLU (compared to 2 for standard MLP)
        # SwiGLU: gate_proj, up_proj, down_proj
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through SwiGLU.

        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)

        Returns:
            Output tensor of shape (batch, seq_len, hidden_size)
        """
        # Compute gate and up projections
        gate = self.gate_proj(x)
        up = self.up_proj(x)

        # Apply SiLU (also known as Swish): x * sigmoid(x)
        gate = nn.functional.silu(gate)

        # Element-wise multiply (gating mechanism)
        hidden_states = gate * up

        # Project down
        hidden_states = self.down_proj(hidden_states)

        # Apply dropout
        hidden_states = self.dropout(hidden_states)

        return hidden_states


# =============================================================================
# FUTURE LEARNING: Areas for Improvement
# =============================================================================

"""
TODO: [Future Learning] SwiGLU / GeGLU Activations
      The MLP class uses standard GELU. Consider switching to SwiGLU
      (used in LLaMA) or GeGLU for better performance in larger models.
      Already implemented in SwiGLU class above for reference.

TODO: [Future Learning] Mixture of Experts (MoE)
      For very large models, implement MoE where only a subset of
      experts are active per token. See: https://arxiv.org/abs/1701.06538

TODO: [Future Learning] Parallel MLP
      In the forward pass, MLP and Attention can run in parallel
      to improve throughput. See: https://arxiv.org/abs/2204.02311

TODO: [Future Learning] Upcast/Downcast Optimization
      For large models, use lower precision for intermediate computations
      and only upcast at the end for better memory efficiency.

TODO: [Future Learning] Expert Parallelism
      For MoE models, distribute experts across multiple GPUs
      to scale beyond single-device memory.
"""
