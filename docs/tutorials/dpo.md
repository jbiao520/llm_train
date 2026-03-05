# DPO Tutorial

This tutorial covers DPO (Direct Preference Optimization), a simpler alternative to RLHF.

## What is DPO?

DPO directly optimizes the model on preference data without needing a separate reward model or reinforcement learning. It's simpler to implement and often works well in practice.

**Why DPO?**
- Simpler than RLHF (no separate reward model)
- More stable training
- Less compute required
- Good alignment results

## DPO vs RLHF

| Aspect | RLHF | DPO |
|--------|------|-----|
| Components | Reward model + PPO | Just preference data |
| Training complexity | High | Moderate |
| Compute needed | More | Less |
| Stability | Can be unstable | More stable |
| Performance | Excellent | Very good |

## Prerequisites

- A fine-tuned model
- Preference dataset (same as RLHF)
- GPU (8GB+ recommended)

## Step 1: Prepare Preference Data

Same format as RLHF:

```json
{"prompt": "Write a poem.", "chosen": "Roses are red...", "rejected": "Poems are okay."}
```

```bash
mkdir -p data

cat > data/dpo.jsonl << 'EOF'
{"prompt": "Summarize this article:", "chosen": "The article discusses AI advances...", "rejected": "It's about tech."}
{"prompt": "Help me write code:", "chosen": "```python\ndef hello():\n    print('Hello!')\n```", "rejected": "Use print()."}
{"prompt": "Tell me a joke:", "chosen": "Why did the developer go broke? Because he used up all his cache!", "rejected": "Haha."}
EOF
```

## Step 2: Configure DPO

Edit `configs/dpo.yaml`:

```yaml
_base_: "base.yaml"

training:
  batch_size: 4
  gradient_accumulation_steps: 2
  learning_rate: 1.0e-5
  num_epochs: 3

# DPO specific
dpo:
  beta: 0.1              # Temperature parameter (lower = closer to reference)
  reference_free: false  # Use reference model or not

model:
  name: "gpt2"
  # Use a reference model for comparison
  reference_model: "gpt2"

data:
  train_file: "data/dpo.jsonl"
  max_seq_length: 512
```

### Key DPO Parameters

| Parameter | Description | Typical Value |
|-----------|-------------|---------------|
| `beta` | Scaling factor | 0.1 - 0.5 |
| `reference_free` | No reference model | false |
| `learning_rate` | Training rate | 1e-5 |

## Step 3: Run DPO Training

```bash
python scripts/train_dpo.py --config configs/dpo.yaml
```

Expected output:

```
==================================================
DPO Training Configuration
==================================================
Config: configs/dpo.yaml
Model: gpt2
Beta: 0.1
Learning rate: 1e-05
==================================================
[Step 10/100] Loss: 0.42 | Accuracy: 68%
[Step 20/100] Loss: 0.35 | Accuracy: 75%
...
```

## Understanding DPO

### The DPO Loss

DPO uses a simple pairwise loss:

```python
# Simplified DPO loss
chosen_logprob = log_prob(chosen_response)
rejected_logprob = log_prob(rejected_response)

# Prefer chosen over rejected
loss = -log_sigmoid((chosen_logprob - rejected_logprob) / beta)
```

This directly encourages the model to assign higher probability to preferred responses.

### Why It Works

DPO can be derived from the RLHF objective:
- Instead of learning a reward model then using PPO
- Direct optimization on preference data
- Equivalent under certain conditions

### Reference Model

The reference model (usually the SFT model before DPO) provides a baseline:

```python
# Compare policy to reference
policy_ratio = policy_logprob / reference_logprob
```

This prevents the model from drifting too far from the original capabilities.

**Future Learning:**
- Theoretical foundations of DPO
- IPO (Identity Preference Optimization)
- SimPO (Simple Preference Optimization)

## Troubleshooting

### Loss Not Decreasing

1. Check preference data format
2. Verify learning rate (try 1e-5 to 5e-6)
3. Ensure model has enough capacity

### Model Ignoring Preferences

1. Increase beta
2. Use reference model
3. More training steps

### Memory Issues

1. Reduce batch size
2. Use gradient checkpointing
3. Reduce sequence length

## Best Practices

### Data Quality

- Clear preference differences between chosen/rejected
- Diverse prompts
- Balanced dataset

### Training

- Start with lower learning rate
- Monitor validation accuracy
- Save best model

### Evaluation

- Test on held-out prompts
- Check for regression in capabilities
- Human evaluation when possible

## When to Use DPO vs RLHF

**Use DPO when:**
- Limited compute resources
- Simpler training pipeline needed
- Preference data is high quality

**Use RLHF when:**
- Maximum alignment quality needed
- More complex reward signals
- Have resources for reward model training

## Code Reference

- DPO Trainer: `src/dpo/trainer.py`
- Config: `configs/dpo.yaml`

## Next Steps

- **[Evaluation](evaluation.md)**: Measure alignment quality
- **[Model Optimizations](../improvements/model-optimizations.md)**: Speed up training
