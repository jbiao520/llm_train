# Configuration Guide

This guide explains all configuration parameters in the YAML config files.

## Configuration File Structure

This project uses YAML configuration files with inheritance:

```yaml
# Inherit from base
_base_: "base.yaml"

# Override specific settings
model:
  name: "custom_model"
```

## Base Configuration

`configs/base.yaml` contains common settings used across all training modes.

### Model Configuration

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `model.name` | string | Model identifier | "gpt2" |
| `model.vocab_size` | int | Vocabulary size | 50257 |
| `model.max_seq_length` | int | Maximum sequence length | 1024 |
| `model.hidden_size` | int | Embedding dimension | 768 |
| `model.num_attention_heads` | int | Number of attention heads | 12 |
| `model.num_hidden_layers` | int | Number of transformer layers | 12 |
| `model.intermediate_size` | int | FFN hidden dimension | 3072 |
| `model.hidden_dropout_prob` | float | Dropout probability | 0.1 |
| `model.attention_dropout_prob` | float | Attention dropout | 0.1 |
| `model.layer_norm_eps` | float | LayerNorm epsilon | 1e-12 |

**Model Size Guide:**

| Model | hidden_size | layers | heads | params |
|-------|-------------|--------|-------|--------|
| Small | 768 |12 |  12 | 124M |
| Medium | 1024 | 24 | 16 | 350M |
| Large | 1280 | 36 | 20 | 774M |
| XL | 1600 | 48 | 25 | 1.5B |

### Training Configuration

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `training.batch_size` | int | Samples per batch | 8 |
| `training.gradient_accumulation_steps` | int | Steps before optimizer step | 4 |
| `training.learning_rate` | float | Initial learning rate | 5e-5 |
| `training.weight_decay` | float | L2 regularization | 0.01 |
| `training.adam_beta1` | float | Adam beta 1 | 0.9 |
| `training.adam_beta2` | float | Adam beta 2 | 0.999 |
| `training.adam_epsilon` | float | Adam epsilon | 1e-8 |
| `training.max_grad_norm` | float | Gradient clipping | 1.0 |
| `training.num_epochs` | int | Training epochs | 3 |
| `training.warmup_ratio` | float | Warmup fraction | 0.1 |
| `training.lr_scheduler_type` | string | Scheduler type | "cosine" |
| `training.seed` | int | Random seed | 42 |

**Effective Batch Size:**
```
effective_batch_size = batch_size × gradient_accumulation_steps
```

### Data Configuration

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `data.train_file` | string | Training data path | "data/train.txt" |
| `data.val_file` | string | Validation data path | "data/val.txt" |
| `data.test_file` | string | Test data path | null |
| `data.max_seq_length` | int | Max tokens per sample | 1024 |
| `data.cache_dir` | string | Cache directory | ".cache" |
| `data.num_workers` | int | DataLoader workers | 2 |
| `data.prefetch_factor` | int | Prefetch batches | 2 |

### Logging Configuration

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `logging.log_interval` | int | Steps between logs | 10 |
| `logging.eval_interval` | int | Steps between eval | 500 |
| `logging.save_interval` | int | Steps between saves | 500 |
| `logging.num_samples` | int | Samples to log | 3 |

### Output Configuration

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `output.checkpoint_dir` | string | Checkpoint path | "checkpoints" |
| `output.log_dir` | string | Log path | "logs" |
| `output.run_name` | string | Run identifier | "experiment1" |
| `output.use_wandb` | bool | Use Weights & Biases | false |
| `output.use_tensorboard` | bool | Use TensorBoard | true |

## Pre-training Configuration

`configs/pretraining.yaml` adds:

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `data.use_concatenated` | bool | Concatenate documents | true |
| `data.sliding_window` | int | Window size for sliding | 512 |

## Fine-tuning Configuration

`configs/finetuning.yaml` adds:

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `model.use_lora` | bool | Use LoRA | false |
| `model.lora_r` | int | LoRA rank | 8 |
| `model.lora_alpha` | int | LoRA alpha | 16 |
| `model.lora_dropout` | float | LoRA dropout | 0.05 |
| `model.lora_target_modules` | list | Target modules | ["c_attn", "c_proj"] |

## RLHF Configuration

`configs/rlhf.yaml` adds:

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `rlhf.reward_model_path` | string | Reward model path | null |
| `rlhf.ppo_epochs` | int | PPO update epochs | 4 |
| `rlhf.clip_epsilon` | float | PPO clipping | 0.2 |
| `rlhf.value_coef` | float | Value loss weight | 0.5 |
| `rlhf.entropy_coef` | float | Entropy bonus | 0.01 |
| `rlhf.gamma` | float | Discount factor | 1.0 |
| `rlhf.lam` | float | GAE lambda | 0.95 |

## DPO Configuration

`configs/dpo.yaml` adds:

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `dpo.beta` | float | Temperature | 0.1 |
| `dpo.reference_free` | bool | No reference model | false |

## Common Configurations

### Quick Start (Small Dataset)

```yaml
model:
  name: "gpt2"
  hidden_size: 768

training:
  batch_size: 4
  learning_rate: 5e-5
  num_epochs: 3
```

### Large Model (Limited GPU)

```yaml
model:
  name: "gpt2"
  hidden_size: 768  # or 1024

training:
  batch_size: 1
  gradient_accumulation_steps: 32
  learning_rate: 3e-5
  max_grad_norm: 0.5
```

### Production Training

```yaml
training:
  batch_size: 16
  gradient_accumulation_steps: 8
  learning_rate: 1e-4
  weight_decay: 0.1
  num_epochs: 10

logging:
  log_interval: 50
  eval_interval: 500
  save_interval: 1000
```

## Tips

1. **Start small:** Test with small config first
2. **Monitor:** Watch training loss and validation
3. **Adjust:** Tune based on results
4. **Document:** Keep track of what works

## Future Learning

- Hydra for advanced config management
- WandB sweeps for hyperparameter search
- Optuna for automated tuning
