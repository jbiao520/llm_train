# LLM Training Project

A comprehensive framework for training Large Language Models (LLMs) from scratch and fine-tuning.

## Features

- **Pre-training**: Train causal language models from scratch on raw text
- **Fine-tuning**: Adapt pre-trained models with LoRA or full-parameter updates
- **RLHF**: Reinforcement Learning from Human Feedback alignment
- **DPO**: Direct Preference Optimization alignment
- **Evaluation**: Perplexity and generation evaluation

## Project Structure

```
llm_train/
├── configs/              # YAML configuration files
│   ├── base.yaml        # Base configuration
│   ├── pretraining.yaml # Pre-training config
│   ├── finetuning.yaml  # Fine-tuning config
│   ├── rlhf.yaml       # RLHF config
│   └── dpo.yaml        # DPO config
├── src/
│   ├── models/         # GPT model implementation
│   │   ├── config.py   # Model configuration
│   │   ├── attention.py # Multi-head attention
│   │   ├── mlp.py      # Feed-forward network
│   │   ├── block.py    # Transformer block
│   │   └── gpt.py      # Complete GPT model
│   ├── data/           # Data loading
│   │   ├── dataset.py  # Dataset classes
│   │   ├── collator.py # Data collators
│   │   └── tokenizer_utils.py
│   ├── utils/          # Training utilities
│   │   ├── scheduler.py # LR schedulers
│   │   ├── checkpoint.py # Checkpoint management
│   │   ├── logger.py   # Logging
│   │   ├── grad_utils.py # Gradient utilities
│   │   └── early_stopping.py
│   ├── pretraining/    # Pre-training module
│   ├── finetuning/     # Fine-tuning module
│   ├── rlhf/          # RLHF module
│   ├── dpo/           # DPO module
│   └── evaluation/    # Evaluation module
├── scripts/           # Entry point scripts
│   ├── pretrain.py
│   ├── finetune.py
│   ├── train_rlhf.py
│   ├── train_dpo.py
│   └── evaluate.py
└── requirements.txt   # Dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Pre-training

```bash
# Prepare your training data (one text per line)
echo "Your training text here" > data/train.txt

# Configure in configs/pretraining.yaml
# Then run:
python scripts/pretrain.py --config configs/pretraining.yaml
```

### Fine-tuning

```bash
# Prepare fine-tuning data (JSONL format)
# {"prompt": "...", "response": "..."}

python scripts/finetune.py --config configs/finetuning.yaml
```

### RLHF

```bash
# Prepare preference data
# {"prompt": "...", "chosen": "...", "rejected": "..."}

python scripts/train_rlhf.py --config configs/rlhf.yaml
```

### DPO

```bash
python scripts/train_dpo.py --config configs/dpo.yaml
```

### Evaluation

```bash
python scripts/evaluate.py --model gpt2 --data data/eval.txt
```

## Model Architecture

This project implements a GPT-style causal transformer:

- **Token Embeddings**: Maps vocabulary to hidden dimension
- **Position Embeddings**: Learnable positional encodings
- **Transformer Blocks**: Multi-head self-attention + FFN
- **Layer Norm**: Pre-norm architecture for stability
- **Language Model Head**: Projects to vocabulary logits

## Configuration

All training is configured via YAML files in `configs/`:

```yaml
model:
  name: "gpt2"
  hidden_size: 768
  num_hidden_layers: 12
  num_attention_heads: 12

training:
  batch_size: 8
  learning_rate: 5.0e-5
  num_epochs: 3

data:
  train_file: "data/train.txt"
  max_seq_length: 1024
```

## Logging

Logs are saved to `logs/` with:
- TensorBoard support
- WandB integration (optional)
- CSV metrics

## Checkpoints

Checkpoints are saved to `checkpoints/`:
- Intermediate checkpoints during training
- Best model based on validation metrics
- Resume training from any checkpoint

## Documentation

For a comprehensive user guide, see the `docs/` directory:

### For Learning

- **[Understanding the Code](docs/understanding/README.md)**: Architecture explanations
  - [Project Structure](docs/understanding/project-structure.md)
  - [Model Architecture](docs/understanding/model-architecture.md)
  - [Attention Mechanism](docs/understanding/attention-mechanism.md)
  - [Data Pipeline](docs/understanding/data-pipeline.md)
  - [Training Pipeline](docs/understanding/training-pipeline.md)

### For Usage

- **[Tutorials](docs/tutorials/README.md)**: Step-by-step guides
  - [Pre-training Tutorial](docs/tutorials/pretraining.md)
  - [Fine-tuning Tutorial](docs/tutorials/finetuning.md)
  - [RLHF Tutorial](docs/tutorials/rlhf.md)
  - [DPO Tutorial](docs/tutorials/dpo.md)
  - [Evaluation Guide](docs/tutorials/evaluation.md)

### For Configuration

- **[Configuration Guide](docs/configuration.md)**: All YAML parameters explained

### For Future Learning

- **[Improvements](docs/improvements/README.md)**: Areas for future exploration
  - [Model Optimizations](docs/improvements/model-optimizations.md)
  - [Training Optimizations](docs/improvements/training-optimizations.md)
  - [Data Optimizations](docs/improvements/data-optimizations.md)

The source code also contains comments marked with `TODO: [Future Learning]` indicating specific areas for improvement and learning.

## Contributing

This is an educational project. Feel free to contribute improvements!

## License

MIT
