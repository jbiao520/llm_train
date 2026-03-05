# Data Pipeline

This document explains how data flows from raw text files to model input in this LLM training project.

## Overview

The data pipeline transforms raw text into model-ready tensors:

```
Raw Text File → Tokenizer → Token IDs → Dataset → DataLoader → Batched Tensors → Model
```

## Data Format Requirements

### Pre-training Data Format

For pre-training, the data should be a plain text file with one text sample per line:

```
This is the first line of training data.
This is the second line of training data.
And so on...
```

### Fine-tuning Data Format

For fine-tuning, use JSONL format (JSON Lines):

```json
{"prompt": "What is the capital of France?", "response": "The capital of France is Paris."}
{"prompt": "Explain photosynthesis:", "response": "Photosynthesis is the process..."}
```

### RLHF/DPO Data Format

For RLHF and DPO, preference data format:

```json
{"prompt": "Write a poem about spring:", "chosen": "Flowers bloom in springtime... (good response)", "rejected": "Spring is okay I guess (poor response)"}
```

## The Tokenization Process

**Location:** `src/data/tokenizer_utils.py`

Tokenization converts text into numbers (token IDs) that the model can process.

```python
from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Encode text
text = "Hello, world!"
tokens = tokenizer.encode(text)
# Output: [15496, 11, 995, 0]  # Token IDs

# Decode back
decoded = tokenizer.decode(tokens)
# Output: "Hello, world!"
```

### Why Tokenize?

Computers can't process raw text directly. Tokenization:
1. Builds a vocabulary of known tokens
2. Maps text to token IDs
3. Handles unknown words (out-of-vocabulary)

**Future Learning:** Explore different tokenization strategies:
- BPE (Byte Pair Encoding) - GPT-2 uses this
- WordPiece - BERT uses this
- SentencePiece - More robust for multiple languages

## Dataset Implementation

**Location:** `src/data/dataset.py`

```python
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, file_path, tokenizer, max_length):
        # Load and tokenize all text
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Read file
        with open(file_path, 'r') as f:
            lines = f.readlines()

        # Tokenize all lines at once (for efficiency)
        self.encodings = tokenizer(
            lines,
            truncation=True,
            max_length=max_length,
            padding='max_length',
            return_tensors='pt'
        )

    def __getitem__(self, idx):
        # Return one item
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx]
        }

    def __len__(self):
        return len(self.encodings['input_ids'])
```

## Data Collator

**Location:** `src/data/collator.py`

The collator creates batches from individual samples:

```python
def collate_fn(batch):
    # batch is list of dicts from Dataset
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])

    # For causal LM, labels are same as input_ids (shifted later)
    labels = input_ids.clone()

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }
```

## DataLoaders and Batching

```python
from torch.utils.data import DataLoader

dataset = TextDataset("train.txt", tokenizer, max_length=1024)

# Create DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=4,      # Parallel data loading
    prefetch_factor=2   # Prefetch batches
)

# Iterate
for batch in dataloader:
    # batch['input_ids'] shape: (8, 1024)
    # Ready for model!
    outputs = model(**batch)
```

## Sliding Window for Pre-training

**Location:** `configs/pretraining.yaml`

For efficient pre-training, use sliding window approach:

```python
# If use_concatenated=True and sliding_window=512:
# Long sequences are created by concatenating multiple documents
# Then split into overlapping windows
```

This maximizes the use of each sequence and provides more training signal.

**Future Learning:**
- Document concatenation strategies
- Hierarchical data loading for large datasets
- Memory-mapped files for huge corpora

## Key Configuration Parameters

In `configs/base.yaml`:

| Parameter | Description |
|-----------|-------------|
| `train_file` | Path to training data |
| `val_file` | Path to validation data |
| `max_seq_length` | Maximum sequence length |
| `num_workers` | Parallel data loading workers |
| `prefetch_factor` | Batches to prefetch |

## Handling Different Data Types

### For Pre-training (Causal LM):
```python
# Input: "The cat sat on the mat"
# Labels: "cat sat on the mat <eos>"
# Predict next token at each position
```

### For Fine-tuning (Instruction Tuning):
```python
# Format: <prompt> <response>
# Loss computed only on response tokens
```

### For RLHF/DPO:
```python
# Load chosen/rejected response pairs
# Compute preference loss
```

## Performance Considerations

### Data Loading Optimizations

1. **Multiple Workers:** Use `num_workers > 0` for parallel loading
2. **Prefetching:** Set `prefetch_factor` to overlap loading with training
3. **Memory Mapping:** For large datasets, use memory-mapped files
4. **Caching:** Cache tokenized data to avoid re-tokenization

```python
# Caching example
dataset = TextDataset(
    "train.txt",
    tokenizer,
    cache_dir=".cache"  # Cached tokenization
)
```

**Future Learning:**
- Optimize data loading with asynchronous I/O
- Implement custom datasets for streaming data
- Study web dataset loading patterns

## Common Issues

### 1. Out of Memory
- **Problem:** Large batch sizes cause OOM
- **Solution:** Reduce batch_size or use gradient accumulation

### 2. Slow Data Loading
- **Problem:** Data loading is bottleneck
- **Solution:** Increase num_workers, use caching

### 3. Tokenization Mismatch
- **Problem:** Different tokenizers for train/eval
- **Solution:** Use same tokenizer instance

## Code Reference

- Dataset: `src/data/dataset.py`
- Collator: `src/data/collator.py`
- Tokenizer: `src/data/tokenizer_utils.py`
- Config: `configs/base.yaml`

## Next Steps

- [Training Pipeline](training-pipeline.md) - The full training loop
- [Tutorials](tutorials/pretraining.md) - Try it yourself!
