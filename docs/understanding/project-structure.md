# Project Structure

This document explains how this LLM training project is organized. Understanding the structure will help you navigate the codebase and find what you need.

## Directory Overview

```
llm_train/
├── configs/              # YAML configuration files
├── src/                 # Source code
├── scripts/              # Entry point scripts
├── docs/                # Documentation (you are here!)
├── logs/                # Training logs
├── checkpoints/         # Saved model checkpoints
└── requirements.txt     # Python dependencies
```

## Detailed Breakdown

### `configs/` - Configuration Files

This directory contains all the configuration files for different training modes.

| File | Purpose |
|------|---------|
| `base.yaml` | Base configuration with common settings |
| `pretraining.yaml` | Pre-training configuration |
| `finetuning.yaml` | Fine-tuning configuration |
| `rlhf.yaml` | RLHF (Reinforcement Learning from Human Feedback) |
| `dpo.yaml` | DPO (Direct Preference Optimization) |

Each config inherits from `base.yaml` using the `_base_` key.

**Future Learning:** Learn about YAML inheritance and configuration management. Consider exploring Hydra for more advanced config management.

### `src/` - Source Code

The core implementation lives here.

#### `src/models/` - Model Architecture

| File | Purpose |
|------|---------|
| `config.py` | Model configuration dataclass |
| `attention.py` | Multi-head causal attention |
| `mlp.py` | Feed-forward network (FFN) |
| `block.py` | Single transformer block |
| `gpt.py` | Complete GPT model |

**Future Learning:** Study the transformer architecture paper "Attention Is All You Need" to understand the foundations.

#### `src/data/` - Data Processing

| File | Purpose |
|------|---------|
| `dataset.py` | Dataset classes for loading text |
| `collator.py` | Data collator for batching |
| `tokenizer_utils.py` | Tokenizer utilities |

**Future Learning:** Learn about different tokenization approaches (BPE, WordPiece, SentencePiece).

#### `src/utils/` - Training Utilities

| File | Purpose |
|------|---------|
| `scheduler.py` | Learning rate schedulers |
| `grad_utils.py` | Gradient utilities (clipping, accumulation) |
| `checkpoint.py` | Checkpoint saving/loading |
| `logger.py` | Logging utilities |
| `early_stopping.py` | Early stopping logic |

#### `src/pretraining/` - Pre-training

| File | Purpose |
|------|---------|
| `trainer.py` | Pre-training loop implementation |

#### `src/finetuning/` - Fine-tuning

| File | Purpose |
|------|---------|
| `trainer.py` | Fine-tuning loop with LoRA support |

#### `src/rlhf/` - RLHF

| File | Purpose |
|------|---------|
| `trainer.py` | PPO training for RLHF |

#### `src/dpo/` - DPO

| File | Purpose |
|------|---------|
| `trainer.py` | Direct Preference Optimization |

#### `src/evaluation/` - Evaluation

| File | Purpose |
|------|---------|
| `metrics.py` | Perplexity and generation metrics |

### `scripts/` - Entry Points

These are the commands you run to start training:

| Script | Usage |
|--------|-------|
| `pretrain.py` | `python scripts/pretrain.py --config configs/pretraining.yaml` |
| `finetune.py` | `python scripts/finetune.py --config configs/finetuning.yaml` |
| `train_rlhf.py` | `python scripts/train_rlhf.py --config configs/rlhf.yaml` |
| `train_dpo.py` | `python scripts/train_dpo.py --config configs/dpo.yaml` |
| `evaluate.py` | `python scripts/evaluate.py --model gpt2 --data data/eval.txt` |

### `docs/` - Documentation

```
docs/
├── understanding/    # Architecture explanations
├── tutorials/       # Step-by-step guides
├── improvements/    # Future improvement areas
└── configuration.md # Config parameter guide
```

## Data Flow

Here's how data flows through the project:

1. **Raw Text** → Tokenizer → Token IDs
2. **Token IDs** → Dataset → Batched Tensors
3. **Batched Tensors** → Model Forward Pass → Logits
4. **Logits + Labels** → Loss Computation
5. **Loss** → Backward Pass → Gradients
6. **Gradients** → Optimizer → Updated Weights

**Future Learning:** Understand gradient accumulation, mixed precision training, and distributed data parallel for scaling.

## Key Files to Know

- `src/models/gpt.py` - The main GPT model
- `src/models/attention.py` - Attention mechanism
- `src/pretraining/trainer.py` - Main training loop
- `configs/base.yaml` - All configurable parameters

## Next Steps

Now that you understand the structure, continue to:
- [Model Architecture](model-architecture.md) - Deep dive into GPT
- [Tutorials](../tutorials/README.md) - Start training!
