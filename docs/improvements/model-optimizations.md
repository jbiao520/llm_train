# Model Optimizations

This document covers techniques to make language models more efficient.

## Overview

Model optimizations focus on:
- Reducing memory usage
- Faster computation
- Smaller model size
- Better inference performance

## Gradient Checkpointing

**What:** Trade compute for memory by recomputing activations during backprop instead of storing them.

**Why:** Enable larger models or longer sequences on limited GPU memory.

**Implementation:**

```python
# Enable gradient checkpointing in transformer blocks
class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

    def forward(self, x, use_checkpointing=False):
        for layer in self.layers:
            if use_checkpointing:
                x = torch.utils.checkpoint.checkpoint(layer, x)
            else:
                x = layer(x)
        return x
```

**Future Learning:**
- Selective checkpointing (checkpoint only some layers)
- Integration with Hugging Face (gradient_checkpointing_enable())

## Flash Attention

**What:** Memory-efficient attention implementation using online softmax.

**Why:** O(N) memory instead of O(N²), enabling longer sequences.

**Implementation:**

```python
# Use PyTorch's scaled_dot_product_attention
import torch.nn.functional as F

attn_output = F.scaled_dot_product_attention(
    q, k, v,
    is_causal=True,
    dropout_p=0.0 if not training else 0.1,
)
```

**Requirements:**
- PyTorch 2.0+
- Compatible GPU (most modern GPUs)

**Future Learning:**
- Flash Attention v2/v3
- Flash Decoding for long-context inference

## Quantization

**What:** Reduce precision of weights (e.g., from FP32 to INT8).

**Why:** Smaller model size, faster inference, enables larger models on limited hardware.

### Post-Training Quantization (PTQ)

```python
# Dynamic quantization (simplest)
model_int8 = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear, nn.Embedding},
    dtype=torch.qint8
)
```

### Quantization-Aware Training (QAT)

```python
# QAT requires training with quantized operations
model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
torch.quantization.prepare_qat(model)
# Train...
model = torch.quantization.convert(model)
```

**Future Learning:**
- AWQ (Activation-aware Weight Quantization)
- GPTQ
- GGML/llama.cpp quantization

## Knowledge Distillation

**What:** Train a smaller "student" model to mimic a larger "teacher" model.

**Why:** Get compact models with similar capabilities.

**Implementation:**

```python
# Teacher: large model
teacher = LargeModel()
teacher.eval()

# Student: smaller model
student = SmallModel()

# Distillation loss
for batch in data:
    teacher_output = teacher(batch)
    student_output = student(batch)

    # Hard labels
    hard_loss = F.cross_entropy(student_output, labels)

    # Soft labels (KL divergence)
    soft_loss = F.kl_div(
        F.log_softmax(student_output / temperature),
        F.softmax(teacher_output / temperature)
    )

    loss = hard_loss + soft_loss * temperature²
```

**Future Learning:**
- MiniMax-M2.5 distillation techniques
- Multi-teacher distillation

## Weight Tying

**What:** Share weights between embedding and output projection.

**Why:** Reduce model parameters.

```python
# In GPT:
self.lm_head = lambda x: F.linear(x, self.embedding.weight.T)
```

This project already implements this!

## LoRA / Adapters

**What:** Add small trainable matrices while keeping pretrained weights frozen.

**Why:** Parameter-efficient fine-tuning.

**Implementation:**

```python
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank=8):
        super().__init__()
        self.A = nn.Parameter(torch.randn(in_dim, rank))
        self.B = nn.Parameter(torch.randn(rank, out_dim))

    def forward(self, x):
        return x @ self.A @ self.B
```

**Future Learning:**
- LoRA+ (optimized learning rates for LoRA)
- QLoRA (LoRA + quantization)
- AdapterFusion

## Multi-Query Attention

**What:** Share K and V projections across attention heads.

**Why:** Reduce KV cache memory for inference.

```python
# Standard: each head has own K, V
# Multi-Query: all heads share single K, V

# During generation, smaller KV cache = more tokens fit in memory
```

## Architecture Variants

**Future Learning Topics:**
- Mixture of Experts (MoE)
- Sparse Transformers
- Linear Transformers
- State Space Models (SSMs/Mamba)

## Summary Table

| Technique | Memory | Compute | Quality | When to Use |
|-----------|--------|---------|---------|-------------|
| Gradient Checkpointing | ↓ | ↑ | Same | Long sequences |
| Flash Attention | ↓↓ | ↓ | Same | Long sequences |
| Quantization (INT8) | ↓↓ | ↓ | ~Same | Inference |
| Distillation | Same | Same | ↓ | Deployment |
| LoRA | Same | Same | ~Same | Fine-tuning |

## Next Steps

- [Training Optimizations](training-optimizations.md) - Speed up training
- [Data Optimizations](data-optimizations.md) - Efficient data handling
