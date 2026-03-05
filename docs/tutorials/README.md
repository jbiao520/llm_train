# Tutorials

Welcome to the Tutorials section! Here you'll find step-by-step guides for training language models.

## What is This Section?

These tutorials walk you through practical examples of using this LLM training framework. Each tutorial includes:
- Prerequisites and setup
- Data preparation
- Configuration
- Running the training
- Evaluating results

## Available Tutorials

### For Beginners

1. **[Pre-training](pretraining.md)**
   - Train a GPT model from scratch on raw text
   - Learn basic training loop concepts
   - First step in LLM journey

2. **[Fine-tuning](finetuning.md)**
   - Adapt a pre-trained model to your data
   - Learn about LoRA and full-parameter tuning
   - Instruction tuning basics

### For Advanced Users

3. **[RLHF](rlhf.md)**
   - Align models with human preferences
   - Understand reinforcement learning from feedback
   - Build helpful assistants

4. **[DPO](dpo.md)**
   - Simpler alignment technique than RLHF
   - Direct preference optimization
   - Efficient alignment training

5. **[Evaluation](evaluation.md)**
   - Measure model quality
   - Perplexity metrics
   - Text generation quality

## Recommended Learning Path

### If You're New to LLMs

1. Start with **[Pre-training](pretraining.md)** to understand the basics
2. Move to **[Fine-tuning](finetuning.md)** to adapt models
3. Learn **[Evaluation](evaluation.md)** to measure progress

### If You Want to Build AI Assistants

1. Pre-train or use a base model
2. Fine-tune on instruction data
3. Apply RLHF or DPO for alignment
4. Evaluate and iterate

## Before You Start

Make sure you have:

1. **Python 3.8+** installed
2. **GPU** (recommended for training, but CPU works for small experiments)
3. **Dependencies installed:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Data prepared** - see each tutorial for format requirements

## Common Steps

All tutorials follow this general pattern:

```bash
# 1. Prepare your data
echo "Your training text" > data/train.txt

# 2. Configure training
# Edit configs/xxx.yaml as needed

# 3. Run training
python scripts/xxx.py --config configs/xxx.yaml

# 4. Evaluate (optional)
python scripts/evaluate.py --model checkpoints/best_model --data data/eval.txt
```

## Configuration

Each training mode has its own configuration file:
- `configs/pretraining.yaml` - Pre-training
- `configs/finetuning.yaml` - Fine-tuning
- `configs/rlhf.yaml` - RLHF
- `configs/dpo.yaml` - DPO

See the [Configuration Guide](../configuration.md) for all parameters.

## Need Help?

- Check the [Understanding Section](../understanding/README.md) for concepts
- Review [Model Optimizations](../improvements/model-optimizations.md) for performance tips
- Look at code comments marked with "Future Learning" for advanced topics

## Next Tutorial

Start with [Pre-training](pretraining.md) to train your first model!
