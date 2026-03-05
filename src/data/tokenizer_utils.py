"""
Tokenization Utilities

Helper functions for tokenization and text processing.
"""

from pathlib import Path
from typing import List, Union

from transformers import (
    GPT2Tokenizer,
    GPT2TokenizerFast,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)


def get_tokenizer(
    model_name: str = "gpt2",
    add_special_tokens: bool = True,
    max_length: int = 1024,
) -> PreTrainedTokenizer:
    """
    Get tokenizer for GPT model.

    Args:
        model_name: Model name or path
        add_special_tokens: Whether to add special tokens
        max_length: Default max length

    Returns:
        Tokenizer instance
    """
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)

    # Set padding token (GPT-2 doesn't have one by default)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.model_max_length = max_length

    return tokenizer


def prepare_tokenizer_for_training(
    tokenizer: PreTrainedTokenizer,
    max_length: int = 1024,
) -> PreTrainedTokenizer:
    """
    Prepare tokenizer for training.

    This ensures:
    - Padding token is set
    - Model max length is configured
    - Special tokens are properly configured

    Args:
        tokenizer: Tokenizer to prepare
        max_length: Maximum sequence length

    Returns:
        Prepared tokenizer
    """
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Set model max length
    tokenizer.model_max_length = max_length

    return tokenizer


def count_tokens(
    text: str,
    tokenizer: PreTrainedTokenizer,
) -> int:
    """
    Count number of tokens in text.

    Args:
        text: Input text
        tokenizer: Tokenizer

    Returns:
        Number of tokens
    """
    return len(tokenizer.encode(text))


def batch_tokenize(
    texts: List[str],
    tokenizer: PreTrainedTokenizer,
    max_length: int = 1024,
    truncation: bool = True,
    padding: bool = True,
) -> dict:
    """
    Tokenize a batch of texts.

    Args:
        texts: List of texts
        tokenizer: Tokenizer
        max_length: Maximum length
        truncation: Whether to truncate
        padding: Whether to pad

    Returns:
        Dictionary with input_ids and attention_mask
    """
    return tokenizer(
        texts,
        max_length=max_length,
        truncation=truncation,
        padding=padding,
        return_tensors="pt",
    )


def decode_tokens(
    token_ids: Union[list, "torch.Tensor"],
    tokenizer: PreTrainedTokenizer,
    skip_special_tokens: bool = True,
) -> str:
    """
    Decode token IDs back to text.

    Args:
        token_ids: Token IDs
        tokenizer: Tokenizer
        skip_special_tokens: Whether to skip special tokens

    Returns:
        Decoded text
    """
    # Convert to list if tensor
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()

    return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


# For type hint without circular import
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import torch
