# RLHF Tutorial

This tutorial explains RLHF (Reinforcement Learning from Human Feedback) and how to use it to align your model.

## What is RLHF?

RLHF is a technique to align language models with human preferences. Instead of just predicting next tokens, the model learns to generate outputs that humans prefer.

**Why RLHF?**
- Makes models more helpful and less harmful
- Improves instruction following
- Reduces toxic/offensive outputs
- Teaches nuanced preferences

## RLHF Overview

RLHF has three main stages:

```
1. Pre-train Model → 2. Fine-tune on Demonstrations → 3. Train Reward Model → 4. RL Fine-tuning
```

This project implements stage 4 (PPO training).

## Prerequisites

- A fine-tuned model (from previous step)
- Preference dataset (human comparisons)
- GPU with adequate memory (16GB+ recommended)

## Step 1: Prepare Preference Data

RLHF requires a preference dataset with human comparisons:

```json
{"prompt": "Write a poem about love.", "chosen": "Roses are red, violets are blue...", "rejected": "Love is okay I guess."}
{"prompt": "Explain quantum physics.", "chosen": "Quantum physics is the study of matter and energy at the most fundamental level...", "rejected": "It's complicated."}
```

Each sample has:
- **Prompt:** The input/query
- **Chosen:** The preferred response
- **Rejected:** The less preferred response

Save as JSONL:

```bash
mkdir -p data

cat > data/rlhf.jsonl << 'EOF'
{"prompt": "Write a haiku about nature:", "chosen": "Golden leaves falling down\nAutumn winds whisper soft\nWinter's near now", "rejected": "Leaves are nice."}
{"prompt": "Explain AI to a child:", "chosen": "Imagine teaching a robot to think and learn, like a baby learns to speak...", "rejected": "AI is computers."}
{"prompt": "Give me a recipe for pasta:", "chosen": "Ingredients:\n- 200g pasta\n- 2 tbsp olive oil\n- 3 cloves garlic\n\nInstructions:\n1. Boil pasta...", "rejected": "Cook pasta."}
EOF
```

### How to Create Preference Data

1. **Generate candidates:** Use your model to generate multiple responses
2. **Human annotation:** Have humans rank/choose preferred responses
3. **Automated preference:** Use rule-based preferences (when possible)

**Future Learning:**
- Efficient preference collection methods
- Constitutional AI (AI-assisted labeling)
- LLM-as-a-judge for preference data

## Step 2: Configure RLHF

Edit `configs/rlhf.yaml`:

```yaml
_base_: "base.yaml"

training:
  batch_size: 2
  gradient_accumulation_steps: 4
  learning_rate: 1.0e-5  # Lower for RL
  num_epochs: 3

# RLHF specific
rlhf:
  # Reward model
  reward_model_path: null  # Use SFT model as initial reward
  # PPO parameters
  ppo_epochs: 4
  clip_epsilon: 0.2       # PPO clipping range
  value_coef: 0.5         # Value loss coefficient
  entropy_coef: 0.01     # Entropy bonus (exploration)
  gamma: 1.0              # Discount factor
  lam: 0.95              # GAE lambda

model:
  name: "gpt2"

data:
  train_file: "data/rlhf.jsonl"
  max_seq_length: 512
```

### Key RLHF Parameters

| Parameter | Description | Typical Value |
|-----------|-------------|---------------|
| `clip_epsilon` | PPO clipping | 0.1 - 0.3 |
| `entropy_coef` | Exploration bonus | 0.01 - 0.1 |
| `value_coef` | Value loss weight | 0.5 |
| `ppo_epochs` | PPO update epochs | 4 |
| `learning_rate` | RL learning rate | 1e-5 to 1e-6 |

## Step 3: Run RLHF Training

```bash
python scripts/train_rlhf.py --config configs/rlhf.yaml
```

Expected output:

```
==================================================
RLHF Training Configuration
==================================================
Config: configs/rlhf.yaml
Reward Model: gpt2
PPO Epochs: 4
Learning rate: 1e-05
==================================================
[Step 10/100] Reward: 0.85 | Policy Loss: -0.12 | Value Loss: 0.23
[Step 20/100] Reward: 0.89 | Policy Loss: -0.15 | Value Loss: 0.18
...
```

## Understanding RLHF

### The RLHF Process

1. **Generate responses** from current policy
2. **Score with reward model** - how good is each response?
3. **PPO update** - improve policy based on rewards
4. **Repeat**

### Reward Model

The reward model predicts human preferences:
- Input: prompt + response
- Output: scalar reward score

**Training:**
- Chosen responses get positive rewards
- Rejected responses get negative rewards

### PPO (Proximal Policy Optimization)

PPO updates the policy while preventing drastic changes:

```python
# Simplified PPO loss
ratio = new_policy / old_policy
clipped_ratio = clip(ratio,  1 + epsilon1 - epsilon,)
loss = -min(ratio * advantage, clipped_ratio * advantage)
```

This keeps training stable and prevents the model from forgetting.

### KL Divergence

RLHF often includes a KL penalty to prevent the model from drifting too far from the original:

```python
kl_loss = kl(new_policy, old_policy)
total_loss = reward_loss - kl_coef * kl_loss
```

## Troubleshooting

### Training Unstable

1. Reduce `learning_rate`
2. Increase `clip_epsilon`
3. Increase `entropy_coef`

### Reward Not Improving

1. Check preference data quality
2. Increase training steps
3. Verify reward model is learning

### Model Output Degrades

1. Add KL penalty (kl_coef)
2. Reduce learning rate
3. Train for fewer epochs

**Future Learning:**
- Understanding reward hacking
- Dealing with reward model errors
- Constitutional AI as alternative

## Comparison: Fine-tuning vs RLHF

| Aspect | Fine-tuning | RLHF |
|--------|-------------|------|
| Data needed | Input-output pairs | Preference comparisons |
| Training type | Supervised | Reinforcement learning |
| Alignment quality | Good | Better |
| Complexity | Lower | Higher |
| Compute | Moderate | Higher |

## When to Use RLHF

- Building helpful AI assistants
- Reducing harmful outputs
- Improving instruction following
- Any case where human preference matters

## Next Steps

- **[DPO](dpo.md)**: Simpler alignment alternative
- **[Evaluation](evaluation.md)**: Measure alignment quality
