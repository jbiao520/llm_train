"""
Transformer Block for GPT

A transformer block (also called layer) consists of:
1. Multi-head self-attention with causal masking
2. Add & Norm (residual connection + layer normalization)
3. Feed-forward network
4. Add & Norm

This implements a "pre-norm" architecture where layer normalization is applied
BEFORE the sub-layer, rather than after (post-norm). Pre-norm is more stable
for training and helps with gradient flow in deep networks.

The residual connection (skip connection) helps with:
- Gradient flow during backpropagation
- Training stability
- Model convergence
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .mlp import MLP


class GPTBlock(nn.Module):
    """
    Single Transformer Block for GPT.

    Architecture (Pre-norm):
        Input x
            -> LayerNorm(x)
            -> Self-Attention(x) + x (residual)
            -> LayerNorm
            -> FeedForward + x (residual)
        Output

    The pre-norm formulation:
        x = x + SelfAttention(LayerNorm(x))
        x = x + MLP(LayerNorm(x))

    This is different from the original "post-norm":
        x = LayerNorm(x + SelfAttention(x))
    """

    def __init__(self, config, layer_idx: int = None):
        super().__init__()
        # Store configuration
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size

        # Layer normalization before attention (pre-norm)
        # LayerNorm is applied to the last dimension (hidden_size)
        self.ln_1 = nn.LayerNorm(
            config.hidden_size,
            eps=config.layer_norm_eps,
        )

        # Self-attention layer
        self.attn = CausalSelfAttention(config)

        # Layer normalization before feed-forward (pre-norm)
        self.ln_2 = nn.LayerNorm(
            config.hidden_size,
            eps=config.layer_norm_eps,
        )

        # Feed-forward network
        self.mlp = MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass through one transformer block.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size)
            attention_mask: Optional mask for attention
            layer_past: Optional KV cache from previous forward pass
            use_cache: Whether to return KV cache for generation

        Returns:
            output: Output tensor (batch, seq_len, hidden_size)
            present: Optional KV cache for generation
        """
        # Get batch and sequence dimensions
        batch_size, seq_len, _ = hidden_states.size()

        # ========== Self-Attention Path ==========
        # Pre-norm: apply layer norm BEFORE attention
        # This helps with training stability in deep networks
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)

        # Self-attention with residual connection
        # The attention layer includes the causal mask internally
        attn_output, present = self.attn(
            hidden_states,
            attention_mask=attention_mask,
            layer_past=layer_past,
            use_cache=use_cache,
        )

        # Residual connection: add original input to attention output
        # This helps with gradient flow and training stability
        hidden_states = residual + attn_output

        # ========== Feed-Forward Path ==========
        # Pre-norm: apply layer norm BEFORE feed-forward
        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)

        # Feed-forward network
        ff_output = self.mlp(hidden_states)

        # Residual connection
        hidden_states = residual + ff_output

        return hidden_states, present


class Transformer(nn.Module):
    """
    Stack of Transformer Blocks.

    This wraps multiple GPTBlock layers and handles:
    - Forward pass through all layers
    - KV cache management for generation
    - Optional output hidden states for debugging
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_layers = config.num_hidden_layers

        # Create a list of transformer blocks
        # Each block has its own parameters
        self.h = nn.ModuleList(
            [GPTBlock(config, layer_idx=i) for i in range(self.num_layers)]
        )

        # Final layer norm (applied after all blocks)
        self.ln_f = nn.LayerNorm(
            config.hidden_size,
            eps=config.layer_norm_eps,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]]:
        """
        Forward pass through all transformer blocks.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size)
            attention_mask: Optional mask for attention
            past_key_values: Optional KV cache from previous forward passes
            use_cache: Whether to return KV cache for generation

        Returns:
            hidden_states: Output tensor (batch, seq_len, hidden_size)
            present: KV cache for generation (layers, 2, batch, heads, seq_len, head_dim)
        """
        # Initialize present key values if needed
        present = () if use_cache else None

        # Expand attention mask for batch if needed
        # This mask combines causal mask with padding mask
        if attention_mask is not None:
            # Ensure mask can broadcast: (batch, 1, 1, seq_len) for each head
            if attention_mask.dim() == 2:
                # (batch, seq_len) -> (batch, 1, 1, seq_len)
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            elif attention_mask.dim() == 3:
                # (batch, 1, seq_len) -> (batch, 1, 1, seq_len)
                attention_mask = attention_mask.unsqueeze(2)

        # Forward through each transformer block
        for i, block in enumerate(self.h):
            # Get past key values for this layer if they exist
            layer_past = None
            if past_key_values is not None:
                layer_past = past_key_values[i]

            # Forward through block
            hidden_states, present_i = block(
                hidden_states,
                attention_mask=attention_mask,
                layer_past=layer_past,
                use_cache=use_cache,
            )

            # Store present for this layer
            if use_cache:
                present = present + (present_i,)

        # Final layer normalization
        hidden_states = self.ln_f(hidden_states)

        return hidden_states, present

    def get_num_params(self) -> int:
        """
        Get total number of parameters in the model.

        Returns:
            Total parameter count
        """
        return sum(p.numel() for p in self.parameters())

    def get_num_trainable_params(self) -> int:
        """
        Get number of trainable parameters.

        Returns:
            Number of parameters that require gradients
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# FUTURE LEARNING: Areas for Improvement
# =============================================================================

"""
TODO: [Future Learning] DeepNorm Initialization
      For very deep models (100+ layers), use DeepNorm to stabilize training.
      Scale initialization based on depth. See: https://arxiv.org/abs/2202.05924

TODO: [Future Learning] Sub-Layer Normalization
      Consider adding QK-Normalization (normalize queries and keys before attention)
      for more stable training. See: https://arxiv.org/abs/2210.15045

TODO: [Future Learning] Gradient Checkpointing in Blocks
      Add checkpointing option to skip storing activations during forward pass.
      Trades compute for memory. Use torch.utils.checkpoint.checkpoint.

TODO: [Future Learning] Parallel Block Execution
      In deep networks, run attention and MLP in parallel to improve throughput.
      Requires careful synchronization.

TODO: [Future Learning] Block-Level Early Exit
      For some inputs, early layers may provide sufficient representation.
      Add early exit capability for faster inference.

TODO: [Future Learning] Modular Block Design
      Make it easy to swap attention, MLP, or normalization components
      for experimentation with new architectures.
"""
