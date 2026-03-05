# Training Optimizations

This document covers techniques to speed up and stabilize LLM training.

## Overview

Training optimizations focus on:
- Faster training
- Better GPU utilization
- More stable training
- Handling larger models

## Mixed Precision Training

**What:** Use FP16 or BF16 instead of FP32 for most computations.

**Why:** ~2x faster training, ~2x less memory.

**Implementation:**

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in dataloader:
    with autocast(dtype=torch.float16):
        outputs = model(**batch)
        loss = outputs['loss']

    # Scale loss, backward, unscale, clip, step
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    scaler.step(optimizer)
    scaler.update()
```

**Key Points:**
- GradScaler handles gradient scaling for loss
- FP16 needs loss scaling, BF16 doesn't
- Use BF16 when available (more stable)

**Future Learning:**
- Automatic Mixed Precision (AMP) best practices
- PyTorch native bf16 support

## Distributed Data Parallel (DDP)

**What:** Train across multiple GPUs by splitting data.

**Why:** Linear speedup with GPU count.

**Implementation:**

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Setup
dist.init_process_group(backend='nccl')
model = model.cuda()
model = DDP(model, device_ids=[local_rank])

# Training loop - same as single GPU
for batch in dataloader:
    outputs = model(**batch)
    loss.backward()
    optimizer.step()
```

**Future Learning:**
- FSDP (Fully Sharded Data Parallel)
- Gradient compression
- Overlap computation and communication

## Gradient Accumulation

**What:** Split large batch across multiple forward passes.

**Why:** Achieve large effective batch size on limited GPU memory.

```python
accumulation_steps = 8
effective_batch_size = batch_size * accumulation_steps

optimizer.zero_grad()
for step, batch in enumerate(dataloader):
    outputs = model(**batch)
    loss = outputs['loss'] / accumulation_steps
    loss.backward()

    if (step + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

## Advanced Optimizers

### AdamW

Standard optimizer with weight decay:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.01,
    betas=(0.9, 0.999)
)
```

### Lion (EvoLved Sign Momentum)

```python
# Newer optimizer, often better than AdamW
optimizer = Lion(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.01
)
```

### Sophia

```python
# Sophia optimizer - better for LLMs
optimizer = SophiaG(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.01,
    rho=0.04
)
```

### L2 Regularization vs Weight Decay

Note: AdamW applies weight decay to all parameters. For better results:
- Don't apply weight decay to biases and layer norms
- Use separate learning rates for different layers

## Learning Rate Schedulers

### Cosine Annealing with Warmup

```python
# Warmup + cosine decay
num_training_steps = len(dataloader) * num_epochs
num_warmup_steps = num_training_steps * warmup_ratio

def lr_lambda(current_step):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

scheduler = LambdaLR(optimizer, lr_lambda)
```

### Other Schedulers

- **Linear decay**: lr goes to 0 linearly
- **Polynomial decay**: Polynomial falloff
- **Constant with warmup**: Warmup then constant
- **Inverse square root**: Common for transformers (BERT)

**Future Learning:**
- Layer-wise learning rate decay (LLRD)
- Cyclical learning rates

## Better Initialization

**What:** Initialize weights better for transformers.

```python
def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)

model.apply(init_weights)
```

## DeepNorm

For very deep transformers:

```python
# Scale residuals in deep models
def deepnorm_init(module, alpha=1.0):
    for name, param in module.named_parameters():
        if 'weight' in name and param.dim() >= 2:
            param.data.mul_(alpha)
```

## Gradient Clipping

**What:** Prevent exploding gradients.

```python
# Clip by norm
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# Or clip by value
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
```

## DataLoader Optimization

```python
# Efficient DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=4,          # Parallel loading
    prefetch_factor=2,     # Batches to prefetch
    pin_memory=True,       # Faster GPU transfer
    persistent_workers=True, # Don't recreate workers
)
```

## Checkpointing

### Saving Checkpoints

```python
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'loss': loss,
}
torch.save(checkpoint, 'checkpoint.pt')
```

### Loading Checkpoints

```python
checkpoint = torch.load('checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

**Future Learning:**
- Distributed checkpointing for large models
- Incremental checkpointing

## Monitoring

Use tools to monitor training:

```python
# TensorBoard
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('logs/')
writer.add_scalar('loss', loss, step)

# Or Weights & Biases
import wandb
wandb.init(project='llm-training')
wandb.log({'loss': loss, 'step': step})
```

## Summary Table

| Technique | Speed | Memory | Complexity |
|-----------|-------|--------|------------|
| Mixed Precision | ++ | -- | Low |
| DDP | ++ | - | Medium |
| Gradient Accumulation | - | ++ | Low |
| Better Optimizer | + | - | Low |
| DataLoader Opt | + | - | Low |

## Next Steps

- [Model Optimizations](model-optimizations.md) - Model efficiency
- [Data Optimizations](data-optimizations.md) - Data handling
