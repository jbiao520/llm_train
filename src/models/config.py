"""
GPT Model Configuration

This module defines the GPTConfig class which holds all hyperparameters
for the GPT (Generative Pre-trained Transformer) model architecture.

Key design decisions:
- Uses GPT-2 style architecture (causal/unidirectional attention)
- Supports arbitrary vocab size, hidden size, and number of layers
- Includes dropout for regularization
"""

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class GPTConfig:
    """
    Configuration class for GPT model.

    Attributes:
        vocab_size: Size of vocabulary (number of unique tokens)
        max_position_embeddings: Maximum sequence length model can handle
        hidden_size: Dimensionality of model embeddings and hidden states
        num_hidden_layers: Number of transformer blocks
        num_attention_heads: Number of attention heads per layer
        intermediate_size: Hidden layer size in feed-forward network
        hidden_dropout_prob: Dropout probability for hidden layers
        attention_dropout_prob: Dropout probability for attention
        layer_norm_eps: Epsilon for layer normalization
        initializer_range: Standard deviation for weight initialization
        use_cache: Whether to use KV cache for generation
        pad_token_id: Token ID used for padding (default: None)
        bos_token_id: Beginning of sequence token ID
        eos_token_id: End of sequence token ID
    """

    # Model architecture parameters
    vocab_size: int = 50257  # GPT-2 vocabulary size
    max_position_embeddings: int = 1024
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072  # typically 4 * hidden_size

    # Regularization
    hidden_dropout_prob: float = 0.1
    attention_dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-12

    # Initialization
    initializer_range: float = 0.02

    # Generation
    use_cache: bool = True
    pad_token_id: Optional[int] = None
    bos_token_id: int = 50256  # GPT-2 bos token
    eos_token_id: int = 50256  # GPT-2 eos token

    # Computed properties
    @property
    def head_dim(self) -> int:
        """Dimension of each attention head (hidden_size / num_attention_heads)"""
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_heads(self) -> int:
        """
        For grouped-query attention (GQA). For standard MHA, equals num_attention_heads.
        We use standard multi-head attention (MHA) for this implementation.
        """
        return self.num_attention_heads

    def __post_init__(self):
        """
        Validate configuration after initialization.

        Raises:
            ValueError: If configuration parameters are invalid
        """
        # Validate hidden_size is divisible by num_attention_heads
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )

        # Validate intermediate_size
        if self.intermediate_size is None:
            # Default: 4x hidden_size (standard in GPT/Transformer)
            self.intermediate_size = 4 * self.hidden_size

        # Validate vocab_size is reasonable
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")

        # Validate sequence length
        if self.max_position_embeddings < 1:
            raise ValueError(
                f"max_position_embeddings must be >= 1, got {self.max_position_embeddings}"
            )


# Pre-defined model configurations for common GPT-2 variants
class GPTSmallConfig(GPTConfig):
    """GPT-2 Small (124M parameters)"""

    def __init__(self, **kwargs):
        super().__init__(
            vocab_size=50257,
            max_position_embeddings=1024,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            **kwargs
        )


class GPTMediumConfig(GPTConfig):
    """GPT-2 Medium (350M parameters)"""

    def __init__(self, **kwargs):
        super().__init__(
            vocab_size=50257,
            max_position_embeddings=1024,
            hidden_size=1024,
            num_attention_heads=16,
            num_hidden_layers=24,
            intermediate_size=4096,
            **kwargs
        )


class GPTLargeConfig(GPTConfig):
    """GPT-2 Large (774M parameters)"""

    def __init__(self, **kwargs):
        super().__init__(
            vocab_size=50257,
            max_position_embeddings=1024,
            hidden_size=1280,
            num_attention_heads=20,
            num_hidden_layers=36,
            intermediate_size=5120,
            **kwargs
        )


class GPTXLConfig(GPTConfig):
    """GPT-2 XL (1.6B parameters)"""

    def __init__(self, **kwargs):
        super().__init__(
            vocab_size=50257,
            max_position_embeddings=1024,
            hidden_size=1600,
            num_attention_heads=25,
            num_hidden_layers=48,
            intermediate_size=6400,
            **kwargs
        )


def get_gpt_config(name: str = "gpt2") -> GPTConfig:
    """
    Factory function to get predefined GPT configuration by name.

    Args:
        name: Model name ("gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl")

    Returns:
        GPTConfig: Configuration object for the specified model

    Raises:
        ValueError: If model name is not recognized
    """
    config_map = {
        "gpt2": GPTSmallConfig,
        "gpt2-small": GPTSmallConfig,
        "gpt2-medium": GPTMediumConfig,
        "gpt2-large": GPTLargeConfig,
        "gpt2-xl": GPTXLConfig,
    }

    if name.lower() not in config_map:
        raise ValueError(
            f"Unknown model: {name}. Available: {list(config_map.keys())}"
        )

    return config_map[name.lower()]()
