"""
Dataset Classes for LLM Training

This module provides dataset implementations for loading and preprocessing
text data for various training stages:

1. TextDataset: For pre-training (next-token prediction)
2. TextClassificationDataset: For classification fine-tuning
3. PreferenceDataset: For RLHF/DPO (pairs of chosen/rejected responses)

Key concepts:
- __getitem__ returns a single sample
- Collator combines samples into batches
- Handles tokenization and padding
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


class TextDataset(Dataset):
    """
    Dataset for causal language model pre-training.

    This dataset reads raw text and prepares it for next-token prediction.
    The model learns to predict the next token given previous tokens.

    Data format expected:
    - One text sample per line (JSONL format)
    - Or plain text files with samples separated by newlines

    Example JSONL:
        {"text": "The quick brown fox jumps over the lazy dog."}
        {"text": "Another sample for training."}
    """

    def __init__(
        self,
        file_path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 1024,
        overwrite_cache: bool = False,
    ):
        """
        Initialize dataset.

        Args:
            file_path: Path to text data file
            tokenizer: Tokenizer for encoding text
            max_length: Maximum sequence length
            overwrite_cache: Whether to overwrite cached tokens
        """
        self.file_path = Path(file_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load and tokenize data
        self.examples = self._load_and_tokenize()

    def _load_and_tokenize(self) -> List[Dict[str, torch.Tensor]]:
        """
        Load text data and tokenize.

        Returns:
            List of tokenized examples with input_ids and attention_mask
        """
        examples = []

        # Read file - support both JSONL and plain text
        if self.file_path.suffix == ".jsonl":
            # JSONL format: one JSON object per line
            with open(self.file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
        else:
            # Plain text: split by newlines
            with open(self.file_path, "r", encoding="utf-8") as f:
                lines = f.read().split("\n")

        # Tokenize each line
        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Parse if JSONL
            if line.startswith("{"):
                try:
                    data = json.loads(line)
                    text = data.get("text", "")
                except json.JSONDecodeError:
                    text = line
            else:
                text = line

            # Skip empty texts
            if not text:
                continue

            # Tokenize
            encoding = self.tokenizer(
                text,
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )

            # Remove batch dimension (dataset returns single items)
            examples.append({
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
            })

        return examples

    def __len__(self) -> int:
        """Return number of examples."""
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single example.

        Args:
            idx: Index of example

        Returns:
            Dictionary with input_ids and attention_mask
        """
        return self.examples[idx]


class ConcatenatedDataset(Dataset):
    """
    Dataset that concatenates multiple documents and chunks into sequences.

    This is commonly used for pre-training where we:
    1. Concatenate multiple documents
    2. Chunk into fixed-length sequences
    3. Use sliding window to create overlapping sequences

    This approach better utilizes the context window and creates more training examples.
    """

    def __init__(
        self,
        file_path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 1024,
        sliding_window: int = None,
    ):
        """
        Initialize concatenated dataset.

        Args:
            file_path: Path to text data
            tokenizer: Tokenizer
            max_length: Maximum sequence length
            sliding_window: Step size for sliding window (if None, uses max_length)
        """
        self.file_path = Path(file_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sliding_window = sliding_window or max_length

        # Load all tokens
        self.tokens = self._load_tokens()

        # Create chunked sequences
        self.sequences = self._create_sequences()

    def _load_tokens(self) -> torch.Tensor:
        """Load all text and tokenize."""
        all_ids = []

        with open(self.file_path, "r", encoding="utf-8") as f:
            if self.file_path.suffix == ".jsonl":
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        text = data.get("text", "")
                    except json.JSONDecodeError:
                        text = line
                else:
                    text = line
            else:
                text = f.read()

        # Tokenize entire text
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor(tokens, dtype=torch.long)

    def _create_sequences(self) -> List[torch.Tensor]:
        """Create overlapping sequences using sliding window."""
        sequences = []
        stride = self.sliding_window

        # Slide window across tokens
        start = 0
        while start < len(self.tokens) - self.max_length:
            end = start + self.max_length
            seq = self.tokens[start:end]
            sequences.append(seq)
            start += stride

        return sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        tokens = self.sequences[idx]

        # Add special tokens
        input_ids = torch.cat([
            torch.tensor([self.tokenizer.bos_token_id]),
            tokens,
            torch.tensor([self.tokenizer.eos_token_id])
        ])

        # Truncate if too long
        if len(input_ids) > self.max_length + 2:
            input_ids = input_ids[:self.max_length + 2]

        # Create attention mask (all 1s for real tokens)
        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


class PreferenceDataset(Dataset):
    """
    Dataset for RLHF/DPO training with preference pairs.

    Each example contains:
    - prompt: The input prompt
    - chosen: The preferred response
    - rejected: The rejected response

    This format is used for Direct Preference Optimization (DPO) and
    RLHF reward model training.

    Example JSONL:
        {"prompt": "What is AI?", "chosen": "AI is...", "rejected": "I don't know"}
    """

    def __init__(
        self,
        file_path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_prompt_length: int = 512,
        max_response_length: int = 512,
    ):
        """
        Initialize preference dataset.

        Args:
            file_path: Path to preference data
            tokenizer: Tokenizer
            max_prompt_length: Maximum prompt length
            max_response_length: Maximum response length
        """
        self.file_path = Path(file_path)
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.max_response_length = max_response_length

        # Load data
        self.examples = self._load_data()

    def _load_data(self) -> List[Dict[str, str]]:
        """Load preference data from file."""
        examples = []

        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                if line.startswith("{"):
                    data = json.loads(line)
                    examples.append({
                        "prompt": data.get("prompt", ""),
                        "chosen": data.get("chosen", ""),
                        "rejected": data.get("rejected", ""),
                    })

        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get preference pair.

        Returns tokenized prompt, chosen, and rejected responses.
        """
        example = self.examples[idx]

        # Tokenize prompt
        prompt_encoding = self.tokenizer(
            example["prompt"],
            max_length=self.max_prompt_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # Tokenize chosen response
        chosen_encoding = self.tokenizer(
            example["chosen"],
            max_length=self.max_response_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # Tokenize rejected response
        rejected_encoding = self.tokenizer(
            example["rejected"],
            max_length=self.max_response_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "prompt_input_ids": prompt_encoding["input_ids"].squeeze(0),
            "prompt_attention_mask": prompt_encoding["attention_mask"].squeeze(0),
            "chosen_input_ids": chosen_encoding["input_ids"].squeeze(0),
            "chosen_attention_mask": chosen_encoding["attention_mask"].squeeze(0),
            "rejected_input_ids": rejected_encoding["input_ids"].squeeze(0),
            "rejected_attention_mask": rejected_encoding["attention_mask"].squeeze(0),
        }


# =============================================================================
# FUTURE LEARNING: Areas for Improvement
# =============================================================================

"""
TODO: [Future Learning] Streaming Datasets
      For very large datasets (100GB+), implement streaming to avoid
      loading all data into memory. Use HuggingFace datasets with streaming=True.

TODO: [Future Learning] Tokenization Caching
      Cache tokenized data to disk to avoid re-tokenization on each run.
      Use mmap for efficient loading of cached data.

TODO: [Future Learning] Memory-Mapped Files
      Use memory mapping for large tokenized datasets to reduce RAM usage.
      See: torch.load(mmap=True) or numpy memmap.

TODO: [Future Learning] Dynamic Batch Size
      Instead of fixed batch sizes, group similar-length sequences together
      to minimize padding and improve efficiency.

TODO: [Future Learning] Data Augmentation
      Add text augmentation techniques like:
      - Back-translation
      - Synonym replacement
      - Paraphrase generation

TODO: [Future Learning] WebDataset Support
      For extremely large-scale training, use WebDataset format
      for efficient streaming from distributed storage.

TODO: [Future Learning] Efficient JSONL Parsing
      Use ijson for streaming JSON parsing instead of loading entire file.
      Better for very large JSONL files.

TODO: [Future Learning] Multi-modal Dataset Support
      Extend to support image-text pairs, audio, or other modalities
      for multi-modal LLM training.
"""
