# Attention Mechanism

This document explains the attention mechanism, the core building block of transformer models.

## What is Attention?

Attention allows the model to weigh the importance of different parts of the input when processing each element. For language, this means the model can focus on relevant words when processing another word.

## Types of Attention in GPT

### Self-Attention

In self-attention, all positions attend to all positions within the same sequence. Every token can "see" every other token.

### Causal (Unidirectional) Attention

GPT uses **causal attention** - each token can only attend to tokens that came before it (including itself), not future tokens. This is essential for autoregressive text generation.

```
Position 0: can see position 0
Position 1: can see positions 0, 1
Position 2: can see positions 0, 1, 2
...
```

## The Attention Formula

The standard attention mechanism (scaled dot-product attention) is:

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

Where:
- **Q** (Query): What I'm looking for
- **K** (Key): What I contain
- **V** (Value): What I can provide
- **d_k**: Dimension of keys (for scaling)

## Multi-Head Attention

Instead of doing one attention computation, GPT uses **multiple attention heads** in parallel. Each head learns different patterns:

```python
# Multi-head attention concept
for head in range(num_heads):
    Q_head = Q[:, :, head * head_dim : (head + 1) * head_dim]
    K_head = K[:, :, head * head_dim : (head + 1) * head_dim]
    V_head = V[:, :, head * head_dim : (head + 1) * head_dim]

    head_output = Attention(Q_head, K_head, V_head)
    outputs.append(head_output)

# Concatenate all heads
output = concat(outputs)
```

**Why Multiple Heads?**
- Some heads might learn grammatical relationships
- Others might learn semantic connections
- Some might capture long-range dependencies

**Future Learning:** Analyze attention patterns in trained models to understand what each head learns (see "A Mathematical Framework for Transformer Attention Patterns").

## Causal Mask Implementation

**Location:** `src/models/attention.py` - `create_causal_mask` function

The causal mask is a lower triangular matrix:

```python
# For sequence length 4:
mask = [
    [0,   -inf, -inf, -inf],   # Position 0: only self
    [0,   0,   -inf, -inf],    # Position 1: see 0, 1
    [0,   0,   0,   -inf],     # Position 2: see 0, 1, 2
    [0,   0,   0,   0],        # Position 3: see all
]
```

Where:
- `0` = can attend
- `-inf` = cannot attend (masked out)

After applying softmax, the masked positions effectively get zero probability.

## Attention Computation Step-by-Step

Here's the full attention computation:

### Step 1: Project to Q, K, V

```python
# Input: hidden_states (batch, seq_len, hidden_size)

# Single linear projection for efficiency (as in GPT-2)
qkv = c_attn(hidden_states)  # (batch, seq_len, 3 * hidden_size)

# Split into Q, K, V
q, k, v = split(qkv, hidden_size)  # Each: (batch, seq_len, hidden_size)
```

### Step 2: Reshape for Multi-Head

```python
# Reshape: (batch, seq_len, hidden) → (batch, heads, seq_len, head_dim)
q = q.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
k = k.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
v = v.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
```

### Step 3: Compute Attention Scores

```python
# Attention scores: (batch, heads, seq_len, seq_len)
attn_scores = torch.matmul(q, k.transpose(-2, -1)) / sqrt(head_dim)
```

### Step 4: Apply Causal Mask

```python
# Add causal mask
attn_scores = attn_scores + causal_mask
```

### Step 5: Softmax

```python
# Get attention probabilities
attn_probs = softmax(attn_scores, dim=-1)
attn_probs = dropout(attn_probs)  # Regularization
```

### Step 6: Apply to Values

```python
# Weighted sum of values
attn_output = torch.matmul(attn_probs, v)
```

### Step 7: Reshape and Project

```python
# Reshape back: (batch, heads, seq_len, head_dim) → (batch, seq_len, hidden)
attn_output = attn_output.transpose(1, 2).contiguous()
attn_output = attn_output.view(batch, seq_len, hidden_size)

# Final projection
attn_output = c_proj(attn_output)
```

## Key Parameters

| Parameter | Description | Typical Value |
|-----------|-------------|--------------|
| `hidden_size` | Model dimension | 768 |
| `num_attention_heads` | Number of heads | 12 |
| `head_dim` | Dimension per head | hidden_size / num_heads = 64 |
| `attention_dropout_prob` | Dropout rate | 0.1 |

## KV Cache for Generation

During autoregressive generation, we cache past key and value tensors to avoid recomputation:

```python
# During generation
if layer_past is not None:
    k = torch.cat([past_key, k], dim=2)
    v = torch.cat([past_value, v], dim=2)

present = (k, v)  # Cache for next step
```

This reduces generation time from O(n²) to O(n) per token.

**Future Learning:** Explore:
- GQA (Grouped Query Attention) for faster inference
- MQA (Multi-Query Attention) for even faster inference
- Flash Attention for memory-efficient training

## Flash Attention

**Location:** `src/models/attention.py` - `FlashCausalAttention` class

This project includes an alternative Flash Attention implementation using PyTorch's `scaled_dot_product_attention`:

```python
# Flash attention (memory efficient)
attn_output = F.scaled_dot_product_attention(
    q, k, v,
    is_causal=True,
    dropout_p=dropout_p if training else 0.0,
)
```

**Benefits:**
- O(N) memory instead of O(N²)
- Faster for long sequences
- Equivalent mathematical results

**Future Learning:**
- Implement custom CUDA kernels
- Study Flash Attention v2 and v3

## Common Issues and Solutions

### 1. Attention Scale Issues
- **Problem:** Large attention scores cause softmax to saturate
- **Solution:** Scale by sqrt(d_k) - hence "scaled dot-product attention"

### 2. Training Instability
- **Problem:** Gradients can become unstable
- **Solution:** Use pre-norm architecture, appropriate learning rate

### 3. Memory for Long Sequences
- **Problem:** O(N²) memory for attention
- **Solution:** Flash Attention, gradient checkpointing, sliding window

## Code Reference

- Main implementation: `src/models/attention.py`
- Key functions: `create_causal_mask`, `CausalSelfAttention`
- Flash variant: `FlashCausalAttention`

## Next Steps

- [Data Pipeline](data-pipeline.md) - How data reaches the model
- [Training Pipeline](training-pipeline.md) - Full training loop
- [Model Optimizations](../improvements/model-optimizations.md) - Speed up attention
