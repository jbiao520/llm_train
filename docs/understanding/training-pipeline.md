# Training Pipeline

This document explains the complete training loop in this LLM training project.

## Overview

The training pipeline consists of these main steps:

```
Data → Forward Pass → Loss Computation → Backward Pass → Optimizer Step → Repeat
```

## The Training Loop

Here's the core training loop:

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        # 1. Forward pass
        outputs = model(**batch)
        loss = outputs['loss']

        # 2. Backward pass
        loss.backward()

        # 3. Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        # 4. Optimizer step
        optimizer.step()
        optimizer.zero_grad()
```

## Step-by-Step Breakdown

### 1. Forward Pass

```python
# Input: tokenized and batched data
batch = {
    'input_ids': torch.tensor([[464, 3517, 6214, ...]]),  # (batch, seq_len)
    'attention_mask': torch.tensor([[1, 1, 1, ...]]),
    'labels': torch.tensor([[464, 3517, 6214, ...]])    # Same as input for causal LM
}

# Forward through model
outputs = model(**batch)

# Output
logits = outputs['logits']    # (batch, seq_len, vocab_size)
loss = outputs['loss']         # Scalar loss value
```

The model predicts the next token at each position. Loss measures how wrong those predictions are.

### 2. Loss Computation

For causal language modeling:

```python
# Input tokens: "The cat sat"
# Target tokens: "cat sat on"

# Model sees: "The cat sat" → predicts next token
# Loss = how close predictions are to actual next tokens

# The model internally shifts logits:
# logits[:, :-1, :] predicts tokens at positions 0, 1, 2, ...
# labels[:, 1:] is tokens at positions 1, 2, 3, ...
# So logits[t] predicts labels[t+1]
```

### 3. Backward Pass

```python
# Compute gradients
loss.backward()

# What happens:
# - loss.backward() computes d(loss)/d(parameters)
# - Gradients stored in .grad attribute of each parameter
# - Chain rule applied through entire model
```

### 4. Gradient Clipping

```python
# Prevent exploding gradients
torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm=1.0)

# This scales down gradients if their norm exceeds max_grad_norm
```

### 5. Optimizer Step

```python
# Update parameters using gradients
optimizer.step()

# Example: Adam optimizer
# m = beta1 * m + (1 - beta1) * grad  # First moment
# v = beta2 * v + (1 - beta2) * grad^2  # Second moment
# param = param - lr * m / (sqrt(v) + epsilon)
```

### 6. Zero Gradients

```python
# Clear gradients for next iteration
optimizer.zero_grad()

# Or use set_to_none=True for efficiency:
optimizer.zero_grad(set_to_none=True)
```

## Gradient Accumulation

For large effective batch sizes that don't fit in memory:

```python
# Config: batch_size=4, gradient_accumulation_steps=8
# Effective batch = 4 * 8 = 32

accumulated_loss = 0

for step, batch in enumerate(dataloader):
    outputs = model(**batch)
    loss = outputs['loss'] / gradient_accumulation_steps
    loss.backward()
    accumulated_loss += loss.item()

    if (step + 1) % gradient_accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

## Learning Rate Scheduling

**Location:** `src/utils/scheduler.py`

The learning rate often changes during training:

### Warmup + Decay

```python
# Common schedule: warmup then decay
# 1. Warmup: gradually increase LR from 0 to target
# 2. Decay: gradually decrease LR (cosine, linear, etc.)
```

In config (`configs/base.yaml`):
```yaml
training:
  learning_rate: 5.0e-5
  warmup_ratio: 0.1  # 10% of training steps for warmup
  lr_scheduler_type: "cosine"
```

### Scheduler Types

| Type | Description |
|------|-------------|
| `linear` | Linear decay to 0 |
| `cosine` | Cosine curve decay |
| `constant` | Fixed learning rate |
| `constant_with_warmup` | Warmup then fixed |

**Future Learning:**
- Study learning rate schedules for transformers
- Explore warmup strategies
- Learn about layer-wise learning rates

## Weight Decay

Weight decay (L2 regularization) helps prevent overfitting:

```python
# AdamW includes weight decay
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=0.01  # Typical value
)
```

Note: Typically only applied to weights, not biases or layer norms.

## Logging and Monitoring

**Location:** `src/utils/logger.py`

During training, track metrics:

```python
# Log training loss
if step % log_interval == 0:
    logger.log({"train_loss": loss.item()})

# Log validation loss
if step % eval_interval == 0:
    val_loss = evaluate(model, val_dataloader)
    logger.log({"val_loss": val_loss})

# Log generated samples
if step % log_interval == 0:
    sample = model.generate(prompt, max_new_tokens=50)
    logger.log({"sample": tokenizer.decode(sample[0])})
```

## Checkpointing

**Location:** `src/utils/checkpoint.py`

Save model state periodically:

```python
# Save checkpoint
checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'step': global_step,
    'loss': loss.item(),
}
torch.save(checkpoint, f"checkpoint_{step}.pt")
```

**Future Learning:**
- Save only best model vs. all checkpoints
- Distributed checkpointing for large models
- Resume training from checkpoint

## Early Stopping

**Location:** `src/utils/early_stopping.py`

Stop training when validation loss stops improving:

```python
early_stopping = EarlyStopping(patience=3)

for epoch in range(num_epochs):
    val_loss = evaluate(model, val_dataloader)

    if early_stopping(val_loss):
        print("Early stopping triggered!")
        break
```

## Mixed Precision Training

For faster training and less memory:

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in dataloader:
    with autocast(dtype=torch.float16):
        outputs = model(**batch)
        loss = outputs['loss']

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    scaler.step(optimizer)
    scaler.update()
```

**Future Learning:**
- Study FP16 vs BF16
- Learn about gradient scaling
- Explore loss scaling

## Complete Training Configuration

In `configs/base.yaml`:

```yaml
training:
  batch_size: 8
  gradient_accumulation_steps: 4  # Effective: 32
  learning_rate: 5.0e-5
  weight_decay: 0.01
  adam_beta1: 0.9
  adam_beta2: 0.999
  max_grad_norm: 1.0
  num_epochs: 3
  warmup_ratio: 0.1
  lr_scheduler_type: "cosine"
```

## Code Reference

- Trainer: `src/pretraining/trainer.py`
- Scheduler: `src/utils/scheduler.py`
- Checkpoint: `src/utils/checkpoint.py`
- Logger: `src/utils/logger.py`
- Config: `configs/base.yaml`

## Next Steps

- [Tutorials](tutorials/pretraining.md) - Start pre-training!
- [Configuration Guide](../configuration.md) - Tune parameters
- [Model Optimizations](../improvements/model-optimizations.md) - Speed up training
