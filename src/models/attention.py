"""
Attention Mechanisms for GPT

This module implements various attention mechanisms used in GPT models.
The key component is causal (unidirectional) attention, which ensures that
each token can only attend to previous tokens, not future ones.

Key concepts:
- Causal attention: Masks future positions to prevent information leakage
- Scaled dot-product attention: Standard attention mechanism from Attention is All You Need
- Multi-head attention: Parallel attention heads for learning different representations
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_causal_mask(
    seq_len: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create a causal (lower triangular) mask for autoregressive generation.

    In causal language modeling, each token should only attend to tokens that
    come before it in the sequence. This function creates a mask where:
    - Positions that can attend have value 0 (or False)
    - Positions that cannot attend (future positions) have value -inf (or True)

    Args:
        seq_len: Length of the sequence
        device: Device to create mask on
        dtype: Data type for the mask

    Returns:
        Shape: (seq_len, seq_len) - Lower triangular matrix

    Example:
        >>> mask = create_causal_mask(4)
        tensor([[0., -inf, -inf, -inf],
                [0., 0., -inf, -inf],
                [0., 0., 0., -inf],
                [0., 0., 0., 0.]])
    """
    # Create lower triangular matrix (including diagonal)
    # torch.tril returns lower triangular part, 1s on and below diagonal
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=dtype))

    # Invert: 1 -> 0 (can attend), 0 -> -inf (cannot attend)
    # This makes it suitable for adding to attention scores
    mask = mask.masked_fill(mask == 0, float("-inf"))
    mask = mask.masked_fill(mask == 1, 0.0)

    return mask


def create_causal_mask_batched(
    seq_len: int,
    batch_size: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create a causal mask for batched sequences.

    Args:
        seq_len: Length of each sequence
        batch_size: Number of sequences in batch
        device: Device to create mask on
        dtype: Data type for the mask

    Returns:
        Shape: (batch_size, seq_len, seq_len)
    """
    # Create base mask then expand to batch dimension
    mask = create_causal_mask(seq_len, device, dtype)
    mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
    return mask


def create_sliding_window_mask(
    seq_len: int,
    window_size: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create a sliding window causal mask.

    This is useful for models like Flash Attention that benefit from
    limiting the attention span. Each token can only attend to:
    - All previous tokens (causal)
    - Plus up to window_size tokens before current position

    Args:
        seq_len: Length of the sequence
        window_size: Size of the sliding window
        device: Device to create mask on
        dtype: Data type for the mask

    Returns:
        Shape: (seq_len, seq_len)
    """
    # Start with causal mask
    mask = create_causal_mask(seq_len, device, dtype)

    # Create sliding window - positions beyond window_size get -inf
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    relative_position = position_ids - position_ids.T

    # Only allow attention within window_size
    window_mask = relative_position < -window_size
    mask = mask.masked_fill(window_mask, float("-inf"))

    return mask


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention for GPT.

    This implements scaled dot-product attention with:
    1. Multiple attention heads for parallel attention patterns
    2. Causal masking to prevent attending to future tokens
    3. Optional dropout for regularization

    Architecture:
    - Input: (batch, seq_len, hidden_size)
    - Project to Q, K, V matrices
    - Split into multiple heads
    - Apply causal mask and compute attention
    - Concatenate heads and project back

    Key optimizations:
    - Use bias in linear projections (as in original GPT-2)
    - Support for efficient kv-cache in generation
    """

    def __init__(self, config):
        super().__init__()
        # Store config for later use
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.max_position_embeddings = config.max_position_embeddings

        # Validate configuration
        assert self.hidden_size % self.num_heads == 0

        # Linear projections for Q, K, V, and output
        # Using bias as in original GPT-2 implementation
        self.c_attn = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=True)
        self.c_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

        # Dropout for attention probabilities
        self.attn_dropout = nn.Dropout(config.attention_dropout_prob)
        # Dropout for output projection
        self.resid_dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass of causal self-attention.

        Args:
            hidden_states: Input tensor of shape (batch, seq_len, hidden_size)
            attention_mask: Optional mask to apply (can include padding mask + causal)
            layer_past: Optional tuple of (past_key, past_value) for generation
            use_cache: Whether to return cached key/value for generation

        Returns:
            attention_output: Output tensor (batch, seq_len, hidden_size)
            present: Optional (key, value) cache for generation
        """
        batch_size, seq_len, _ = hidden_states.size()

        # Step 1: Project input to Q, K, V
        # Shape: (batch, seq_len, 3 * hidden_size)
        qkv = self.c_attn(hidden_states)

        # Split into Q, K, V
        # Each: (batch, seq_len, hidden_size)
        q, k, v = qkv.split(self.hidden_size, dim=2)

        # Step 2: Reshape for multi-head attention
        # New shape: (batch, num_heads, seq_len, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Step 3: Handle KV cache for generation
        if layer_past is not None:
            past_key, past_value = layer_past
            # Concatenate past with current
            k = torch.cat([past_key, k], dim=2)
            v = torch.cat([past_value, v], dim=2)

        # Store cache if requested
        present = (k, v) if use_cache else None

        # Step 4: Compute attention scores
        # Scale Q before matmul (prevents large dot products)
        # Attention formula: softmax(QK^T / sqrt(d_k)) * V
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Step 5: Apply causal mask
        # Create causal mask for current sequence length
        causal_mask = create_causal_mask(
            seq_len, device=hidden_states.device, dtype=attn_scores.dtype
        )

        # Expand mask for batch and heads if not already provided
        if attention_mask is not None:
            # attention_mask shape: (batch, 1, 1, seq_len) or (batch, seq_len)
            # Reshape to broadcast properly
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            elif attention_mask.dim() == 3:
                attention_mask = attention_mask.unsqueeze(1)
            # Combine with causal mask
            attention_mask = attention_mask + causal_mask
            attn_scores = attn_scores + attention_mask
        else:
            # Use causal mask only
            causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
            attn_scores = attn_scores + causal_mask

        # Step 6: Apply softmax to get attention probabilities
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        # Step 7: Apply attention to values
        attn_output = torch.matmul(attn_probs, v)

        # Step 8: Reshape and project output
        # (batch, num_heads, seq_len, head_dim) -> (batch, seq_len, hidden_size)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)

        # Final projection with residual dropout
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        return attn_output, present


class FlashCausalAttention(nn.Module):
    """
    Memory-efficient causal attention using Flash Attention.

    This is a drop-in replacement for CausalSelfAttention that uses
    Flash Attention for O(N) memory complexity instead of O(N^2).

    Note: Requires PyTorch 2.0+ with Flash Attention available.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim

        assert self.hidden_size % self.num_heads == 0

        # Single projection for Q, K, V (more efficient)
        self.c_attn = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=True)
        self.c_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

        self.attn_dropout = nn.Dropout(config.attention_dropout_prob)
        self.resid_dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass using Flash Attention.

        Note: Flash Attention doesn't support custom attention mask the same way.
        Use sdpa (scaled_dot_product_attention) which handles this efficiently.
        """
        batch_size, seq_len, _ = hidden_states.size()

        # Project to Q, K, V
        qkv = self.c_attn(hidden_states)
        q, k, v = qkv.split(self.hidden_size, dim=2)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Handle KV cache
        if layer_past is not None:
            past_key, past_value = layer_past
            k = torch.cat([past_key, k], dim=2)
            v = torch.cat([past_value, v], dim=2)

        present = (k, v) if use_cache else None

        # Create causal mask as attention mask
        # PyTorch's SDPA with is_causal=True handles this efficiently
        if attention_mask is not None:
            # Combine causal with padding mask
            # PyTorch expects: (batch, seq_len) -> (batch, 1, seq_len, seq_len)
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            # For SDPA, we use is_causal=True and combine padding via a mask
            attn_mask = attention_mask.squeeze(1).squeeze(1)  # (batch, seq_len)
            is_causal = True
        else:
            attn_mask = None
            is_causal = True

        # Use scaled_dot_product_attention (Flash Attention when available)
        # This is PyTorch 2.0+ API
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=is_causal,
        )

        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)

        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        return attn_output, present


# =============================================================================
# FUTURE LEARNING: Areas for Improvement
# =============================================================================

"""
TODO: [Future Learning] Flash Attention v2/v3
      The FlashCausalAttention can be improved with Flash Attention v2
      which has better memory efficiency and performance.
      See: https://github.com/Dao-AILab/flash-attention

TODO: [Future Learning] Paged Attention
      For long-form generation, implement vLLM's paged attention
      to reduce memory fragmentation during KV cache management.
      See: https://arxiv.org/abs/2309.06180

TODO: [Future Learning] Multi-Query Attention (MQA)
      Share K and V projections across all heads to reduce KV cache size.
      Trade-off: Slightly lower quality but much faster inference.

TODO: [Future Learning] Grouped-Query Attention (GQA)
      Middle ground between MHA and MQA. Share K,V across groups of heads.
      See: https://arxiv.org/abs/2305.13245

TODO: [Future Learning] Sliding Window Attention
      For very long sequences, limit attention to a window size.
      Efficiently implement with causal masking.

TODO: [Future Learning] Ring Attention
      For distributed training across multiple GPUs with long contexts.
      Process attention in chunks while streaming KV across devices.
"""
