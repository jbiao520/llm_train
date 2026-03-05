# Data Optimizations

This document covers techniques to make data loading and processing more efficient.

## Overview

Data optimizations focus on:
- Faster data loading
- Handling larger datasets
- Efficient preprocessing
- Memory management

## Tokenizer Caching

**What:** Cache tokenized data to avoid re-tokenization.

**Why:** Tokenization can be slow; do it once.

```python
from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Cache tokenization
class CachedDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Check cache first
        cache_path = f".cache/{file_path}.pt"
        if os.path.exists(cache_path):
            self.encodings = torch.load(cache_path)
        else:
            # Tokenize and cache
            with open(file_path, 'r') as f:
                lines = f.readlines()
            self.encodings = tokenizer(
                lines,
                truncation=True,
                max_length=max_length,
                padding='max_length',
                return_tensors='pt'
            )
            os.makedirs(".cache", exist_ok=True)
            torch.save(self.encodings, cache_path)
```

## Memory-Mapped Datasets

**What:** Use memory mapping to load large files without loading into RAM.

**Why:** Handle datasets larger than available memory.

```python
import mmap

class MemoryMappedDataset(Dataset):
    def __init__(self, file_path):
        self.file_path = file_path
        with open(file_path, 'r') as f:
            # Get total lines without loading file
            self.total_lines = sum(1 for _ in f)

    def __getitem__(self, idx):
        with open(self.file_path, 'r') as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                # Find and read specific line
                for i, line in enumerate(mm):
                    if i == idx:
                        return line.decode().strip()
```

## Streaming Datasets

**What:** Process data lazily instead of loading all at once.

**Why:** Handle unlimited-size datasets.

```python
class StreamingDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length):
        self.file_path = file_path
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        # Return estimated length
        with open(self.file_path) as f:
            return sum(1 for _ in f)

    def __getitem__(self, idx):
        # Only load one item at a time
        with open(self.file_path) as f:
            for i, line in enumerate(f):
                if i == idx:
                    return self.tokenizer(
                        line.strip(),
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors='pt'
                    )
```

## Efficient Batching

**What:** Variable-length batching instead of fixed-length padding.

**Why:** Reduce wasted computation on padding tokens.

```python
# Sort by length for efficient packing
def collate_fn(batch):
    # Sort batch by sequence length (descending)
    batch.sort(key=lambda x: x['input_ids'].shape[1], reverse=True)

    # Stack with padding
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [item['input_ids'].squeeze() for item in batch],
        batch_first=True,
        padding_value=tokenizer.pad_token_id
    )

    return {'input_ids': input_ids}
```

## Data Preprocessing

### Tokenization Best Practices

```python
# Fast tokenization
tokenizer = GPT2Tokenizer.from_pretrained(
    "gpt2",
    use_fast=True  # Use fast tokenizer
)

# Batch tokenization (faster)
encodings = tokenizer(
    text_list,  # List of strings
    batch_size=1000,
    truncation=True,
    max_length=512
)
```

### Data Augmentation for Text

```python
# Back-translation augmentation
# 1. Translate English → French → English
# 2. Use paraphrasing

# Synonym replacement
import random
def synonym_replace(text, n=1):
    words = text.split()
    # Replace n words with synonyms
    return ' '.join(words)

# Random insertion/ deletion/ swap
```

**Future Learning:**
- LLM-based data augmentation
- Self-instruct for data generation

## Parallel Data Loading

```python
from torch.utils.data import DataLoader

dataloader = DataLoader(
    dataset,
    batch_size=16,
    num_workers=4,          # Multiple processes
    prefetch_factor=2,      # Batches per worker
    pin_memory=True,        # Faster GPU transfer
    persistent_workers=True,  # Keep workers alive
    collate_fn=collate_fn
)
```

## Handling Imbalanced Data

### Weighted Sampling

```python
# Sample more from rare classes
sample_weights = [1.0 / class_counts[label] for label in labels]
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights)
)
dataloader = DataLoader(dataset, sampler=sampler)
```

### Oversampling/Undersampling

```python
# Oversample minority class
minority_dataset = dataset.filter(lambda x: x['label'] == minority_class)
minority_samples = random.choices(minority_dataset, k=oversample_count)

# Combine with majority
balanced_dataset = majority_dataset + minority_samples
```

## Large-Scale Data Processing

### Using HuggingFace Datasets

```python
from datasets import load_dataset

# Load from disk (streaming)
dataset = load_dataset(
    'json',
    data_files='data/*.jsonl',
    split='train',
    streaming=True  # Don't download
)

# Process in batches
for batch in dataset.batch(batch_size=1000):
    # Process batch
    pass
```

**Future Learning:**
- Apache Arrow for efficient data formats
- Petastorm for deep learning data loading

## Summary Table

| Technique | Speed | Memory | Complexity |
|-----------|-------|--------|------------|
| Caching | ++ | + | Low |
| Memory Mapping | - | ++ | Medium |
| Streaming | ++ | ++ | Medium |
| Better Batching | + | + | Medium |
| Parallel Loading | ++ | - | Low |

## Next Steps

- [Model Optimizations](model-optimizations.md) - Model efficiency
- [Training Optimizations](training-optimizations.md) - Training speed
