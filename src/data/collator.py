"""
Data Collators for LLM Training

A collator combines individual examples from a dataset into batches.
This is crucial for:
1. Dynamic padding (pad to longest in batch, not max_length)
2. Creating attention masks
3. Handling different sequence lengths efficiently

Using dynamic padding reduces computation significantly since we don't
pad everything to max_length unnecessarily.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import torch
from transformers import PreTrainedTokenizerBase


@dataclass
class DataCollatorForLanguageModeling:
    """
    Data collator for causal language modeling.

    This collator:
    1. Dynamically pads sequences to longest in batch
    2. Creates attention masks
    3. Optionally creates labels for LM training

    Using dynamic padding is more efficient than static padding to max_length.
    """

    tokenizer: PreTrainedTokenizerBase
    mlm: bool = False  # Whether to use masked LM (BERT-style)
    mlm_probability: float = 0.15
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate features into batch.

        Args:
            features: List of examples from dataset

        Returns:
            Batched tensors
        """
        # Extract input_ids and attention_mask
        # Convert to tensors if needed
        batch = {}

        if "input_ids" in features[0]:
            # Get input_ids as list, pad dynamically
            input_ids = [f["input_ids"] for f in features]

            # Pad sequences to longest in batch
            padded = self.tokenizer.pad(
                {
                    "input_ids": input_ids,
                },
                padding=True,
                max_length=None,  # Dynamic padding
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors="pt",
            )
            batch["input_ids"] = padded["input_ids"]
            batch["attention_mask"] = padded["attention_mask"]

            # For causal LM, labels are same as input_ids
            # This makes sense because we predict next token
            if "labels" in features[0]:
                labels = [f["labels"] for f in features]
                padded_labels = self.tokenizer.pad(
                    {"input_ids": labels},
                    padding=True,
                    max_length=None,
                    pad_to_multiple_of=self.pad_to_multiple_of,
                    return_tensors="pt",
                )
                # Replace padding with -100 so it's ignored in loss
                labels = padded_labels["input_ids"]
                labels[labels == self.tokenizer.pad_token_id] = -100
                batch["labels"] = labels
            else:
                # Use input_ids as labels (shifted in forward)
                batch["labels"] = batch["input_ids"].clone()

        return batch


@dataclass
class DataCollatorForSupervisedFineTuning:
    """
    Data collator for supervised fine-tuning (SFT).

    For instruction tuning / SFT, we have:
    - prompt: The instruction/input
    - response: The expected output

    The model is trained to generate the response given the prompt.
    """

    tokenizer: PreTrainedTokenizerBase
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate features into batch."""
        batch = {}

        # Handle prompt-response pairs
        if "prompt_input_ids" in features[0]:
            # Stack all tensors
            batch["prompt_input_ids"] = torch.stack([f["prompt_input_ids"] for f in features])
            batch["prompt_attention_mask"] = torch.stack([f["prompt_attention_mask"] for f in features])
            batch["response_input_ids"] = torch.stack([f["response_input_ids"] for f in features])
            batch["response_attention_mask"] = torch.stack([f["response_attention_mask"] for f in features])

            # Concatenate prompt + response for input
            # Format: [BOS] prompt [EOS] response [EOS]
            batch["input_ids"] = torch.cat([
                batch["prompt_input_ids"],
                batch["response_input_ids"]
            ], dim=1)

            # Create attention mask
            batch["attention_mask"] = torch.cat([
                batch["prompt_attention_mask"],
                batch["response_attention_mask"]
            ], dim=1)

            # Labels: -100 for prompt (we only train on response)
            labels = torch.full_like(batch["input_ids"], -100)
            # Only labels for response part
            prompt_len = batch["prompt_input_ids"].size(1)
            labels[:, prompt_len:] = batch["response_input_ids"][:, :]

            # Replace pad tokens with -100
            labels[labels == self.tokenizer.pad_token_id] = -100
            batch["labels"] = labels

        return batch


@dataclass
class DataCollatorForPreference:
    """
    Data collator for DPO/RLHF preference data.

    Each example has prompt, chosen response, and rejected response.
    We process each separately to compute preference loss.
    """

    tokenizer: PreTrainedTokenizerBase
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate preference examples."""
        batch = {}

        # Stack all tensors
        for key in ["prompt_input_ids", "prompt_attention_mask",
                    "chosen_input_ids", "chosen_attention_mask",
                    "rejected_input_ids", "rejected_attention_mask"]:
            if key in features[0]:
                batch[key] = torch.stack([f[key] for f in features])

        # For DPO, we concatenate prompt with each response
        # Chosen: [BOS] prompt [EOS] chosen [EOS]
        chosen_input = torch.cat([
            batch["prompt_input_ids"],
            batch["chosen_input_ids"]
        ], dim=1)

        rejected_input = torch.cat([
            batch["prompt_input_ids"],
            batch["rejected_input_ids"]
        ], dim=1)

        # Attention masks
        chosen_mask = torch.cat([
            batch["prompt_attention_mask"],
            batch["chosen_attention_mask"]
        ], dim=1)

        rejected_mask = torch.cat([
            batch["prompt_attention_mask"],
            batch["rejected_attention_mask"]
        ], dim=1)

        # Pad if needed
        if self.pad_to_multiple_of:
            # Calculate new length
            max_len = max(chosen_input.size(1), rejected_input.size(1))
            new_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of

            # Pad chosen
            if chosen_input.size(1) < new_len:
                chosen_input = torch.cat([
                    chosen_input,
                    torch.full((chosen_input.size(0), new_len - chosen_input.size(1)),
                              self.tokenizer.pad_token_id, dtype=chosen_input.dtype)
                ], dim=1)
                chosen_mask = torch.cat([
                    chosen_mask,
                    torch.zeros((chosen_mask.size(0), new_len - chosen_mask.size(1)), dtype=chosen_mask.dtype)
                ], dim=1)

            # Pad rejected
            if rejected_input.size(1) < new_len:
                rejected_input = torch.cat([
                    rejected_input,
                    torch.full((rejected_input.size(0), new_len - rejected_input.size(1)),
                              self.tokenizer.pad_token_id, dtype=rejected_input.dtype)
                ], dim=1)
                rejected_mask = torch.cat([
                    rejected_mask,
                    torch.zeros((rejected_mask.size(0), new_len - rejected_mask.size(1)), dtype=rejected_mask.dtype)
                ], dim=1)

        batch["chosen_input_ids"] = chosen_input
        batch["chosen_attention_mask"] = chosen_mask
        batch["rejected_input_ids"] = rejected_input
        batch["rejected_attention_mask"] = rejected_mask

        return batch
