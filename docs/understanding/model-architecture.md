# Model Architecture

This document explains the GPT (Generative Pre-trained Transformer) model architecture implemented in this project.

## What is GPT?

GPT is a decoder-only transformer model that generates text one token at a time. It's pre-trained on large amounts of text to predict the next token, learning rich representations of language.

## Architecture Overview

The GPT model consists of these main components:

```
Input Tokens → Embeddings → Transformer Blocks → LayerNorm → LM Head → Output
```

Let's explore each component:

## 1. Token Embeddings

**Location:** `src/models/gpt.py` - `GPTEmbedding` class

Token embeddings convert discrete token IDs (numbers representing words/subwords) into dense vectors that the model can process.

```python
# Simplified concept
token_embedding = nn.Embedding(vocab_size, hidden_size)
# Input: token_id (scalar)
# Output: vector of size hidden_size
```

**Key Concept:** Each unique token gets its own learnable vector. The model learns the best representation for each token during training.

**Future Learning:** Explore different embedding strategies:
- Learned vs. fixed embeddings
- Byte Pair Encoding (BPE) tokenization
- SentencePiece vs. HuggingFace tokenizers

## 2. Position Embeddings

**Location:** `src/models/gpt.py` - `GPTEmbedding` class

Transformers don't inherently understand word order. Position embeddings add information about where each token is in the sequence.

```python
# Simplified concept
position_embedding = nn.Embedding(max_position, hidden_size)
# Input: position (0, 1, 2, ...)
# Output: vector representing that position
```

**Key Concept:** The final input = Token Embedding + Position Embedding

**Future Learning:** Explore alternative position encodings:
- Sinusoidal positional encodings (original Transformer)
- Relative positional encodings (T5, ALiBi)
- Rotary Position Embedding (RoPE)

## 3. Transformer Blocks

**Location:** `src/models/block.py` - `Transformer` class

A stack of identical transformer blocks. Each block contains:
- Multi-head self-attention
- Feed-forward network (MLP)
- Layer normalization
- Residual connections

```python
# Simplified block structure
for layer in range(num_layers):
    # Self-attention with residual
    attn_output = self.attention(layernorm(input))
    input = input + attn_output

    # MLP with residual
    mlp_output = self.mlp(layernorm(input))
    input = input + mlp_output
```

**Key Concept:** The "pre-norm" architecture (LayerNorm before attention/MLP) provides better training stability than post-norm.

**Future Learning:** Study variations:
- Pre-norm vs. post-norm
- DeepNorm for very deep models
- Sparse transformer patterns

## 4. Multi-Head Self-Attention

**Location:** `src/models/attention.py` - `CausalSelfAttention` class

This is the core mechanism that allows the model to weigh the importance of different tokens when processing each position.

**Key Concept:** "Causal" means each token can only attend to previous tokens (not future ones). This is essential for text generation.

**See Also:** [Attention Mechanism](attention-mechanism.md) for detailed explanation

## 5. Feed-Forward Network (MLP)

**Location:** `src/models/mlp.py`

Each transformer block contains a feed-forward network:

```python
# Standard GPT MLP
hidden_states → Linear (hidden → intermediate) → GELU → Linear (intermediate → hidden)
```

The intermediate size is typically 4x the hidden size (e.g., 768 → 3072).

**Future Learning:** Explore MLP variations:
- SwiGLU, GeGLU activations
- MoE (Mixture of Experts) for larger models
- Gated linear units

## 6. Language Model Head

**Location:** `src/models/gpt.py` - `GPTLMHead` class

The final layer that projects hidden states to vocabulary logits:

```python
# Simplified
logits = linear(hidden_states, vocab_size)
# Output shape: (batch, seq_len, vocab_size)
```

**Key Concept:** Weight tying - the output projection shares weights with the input token embeddings. This reduces parameters and often improves performance.

## Configuration Parameters

The model is configured in `configs/base.yaml`:

| Parameter | Description | Typical Value |
|-----------|-------------|---------------|
| `vocab_size` | Number of unique tokens | 50257 (GPT-2) |
| `hidden_size` | Dimension of embeddings | 768 (small), 1024 (medium) |
| `num_hidden_layers` | Number of transformer blocks | 12 (small), 36 (large) |
| `num_attention_heads` | Number of attention heads | 12 |
| `intermediate_size` | FFN intermediate dimension | 4 × hidden_size |
| `max_position_embeddings` | Maximum sequence length | 1024 |

## Data Flow Through the Model

```
Input: "The cat sat"
         ↓
Token IDs: [464, 3517, 6214]
         ↓
Token Embeddings: (3, 768)
         ↓
+ Position Embeddings: (3, 768)
         ↓
Transformer Blocks × 12
  - Each block applies attention + MLP
         ↓
LayerNorm
         ↓
Linear(vocab_size)
         ↓
Output Logits: (3, 50257)
         ↓
Next token prediction
```

## Loss Function

For causal language modeling, we predict the next token:

```python
# Input tokens: "The cat sat"
# Target tokens: "cat sat on"

logits = model(input_ids)
# Shift logits left by 1
# Compare with target tokens
loss = cross_entropy(shifted_logits, targets)
```

## Key Implementation Details

1. **Causal Mask:** A lower triangular mask ensures each position only attends to previous positions

2. **KV Cache:** During generation, we cache key and value tensors to speed up autoregressive decoding

3. **Weight Initialization:** GPT-2 uses normal distribution with std=0.02

**Future Learning:** Explore:
- Gradient checkpointing for memory efficiency
- Flash Attention for faster training
- Quantization for deployment

## Code Reference

- Main model: `src/models/gpt.py`
- Config: `src/models/config.py`
- Attention: `src/models/attention.py`
- MLP: `src/models/mlp.py`
- Block: `src/models/block.py`

## Next Steps

- [Attention Mechanism](attention-mechanism.md) - Deep dive into attention
- [Data Pipeline](data-pipeline.md) - Understand data flow
- [Tutorials](../tutorials/pretraining.md) - Try pre-training!
