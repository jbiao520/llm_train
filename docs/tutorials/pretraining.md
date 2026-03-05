# Pre-training Tutorial

This tutorial walks you through pre-training a GPT model from scratch on raw text data.

## What is Pre-training?

Pre-training is the initial phase where a model learns language from large amounts of raw text. The model learns to predict the next token (next word/subword) given the previous context.

After pre-training, the model:
- Understands language structure
- Has learned general knowledge from text
- Can be fine-tuned for specific tasks

## Prerequisites

- Python 3.8+
- PyTorch installed
- GPU (recommended for reasonable training speed)
- Text data for training

## Step 1: Prepare Your Data

Create a text file with your training data. Each line should be one text sample:

```bash
# Create data directory
mkdir -p data

# Create training data (one sentence per line)
echo "The quick brown fox jumps over the lazy dog." > data/train.txt
echo "Machine learning is a subset of artificial intelligence." >> data/train.txt
echo "Natural language processing deals with understanding text." >> data/train.txt
# ... add more data
```

For meaningful pre-training, you'll need significantly more data (ideally millions of lines). For testing, even a small file works.

**Tip:** For large datasets, consider using:
- Wikipedia dumps
- Common Crawl
- BookCorpus
- The Pile

### Validation Data

Create a separate validation file:

```bash
# Create validation data
echo "This is a validation sentence." > data/val.txt
echo "Another validation example." >> data/val.txt
```

## Step 2: Configure Training

Edit `configs/pretraining.yaml`:

```yaml
# Model configuration
model:
  name: "gpt2"
  hidden_size: 768
  num_hidden_layers: 12
  num_attention_heads: 12

# Training configuration
training:
  batch_size: 8
  gradient_accumulation_steps: 4  # Effective batch = 8 * 4 = 32
  learning_rate: 5.0e-5
  num_epochs: 3

# Data paths
data:
  train_file: "data/train.txt"
  val_file: "data/val.txt"
  max_seq_length: 1024
```

### Key Parameters

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `batch_size` | Samples per batch | 8 (adjust for GPU memory) |
| `learning_rate` | Optimization rate | 5e-5 to 1e-4 |
| `num_epochs` | Training passes | 1-3 for testing, more for production |
| `max_seq_length` | Max tokens per sample | 1024 (adjust for memory) |

**Future Learning:** Experiment with different model sizes:
- GPT-2 Small: hidden_size=768, layers=12
- GPT-2 Medium: hidden_size=1024, layers=24
- GPT-2 Large: hidden_size=1280, layers=36

## Step 3: Run Training

```bash
# From project root
python scripts/pretrain.py --config configs/pretraining.yaml
```

You should see output like:

```
==================================================
Pre-training Configuration
==================================================
Config: configs/pretraining.yaml
Model: gpt2
Hidden size: 768
Layers: 12
Batch size: 8
Learning rate: 5e-05
Epochs: 3
==================================================
[Step 10/100] Loss: 4.23 | LR: 1.0e-06
[Step 20/100] Loss: 3.87 | LR: 2.0e-06
...
```

### Training Options

**Resume from checkpoint:**
```bash
python scripts/pretrain.py --config configs/pretraining.yaml --resume
```

**Custom output directory:**
```bash
python scripts/pretrain.py --config configs/pretraining.yaml --output-dir my_checkpoints
```

## Step 4: Monitor Training

Checkpoints and logs are saved to:
- Checkpoints: `checkpoints/`
- Logs: `logs/`

### View Logs

```bash
# Check training progress
ls checkpoints/

# Check logs
ls logs/
```

### Expected Loss Behavior

Training loss should decrease over time:
- Initial: 5-10 (random initialization)
- After some training: 3-5
- Well-trained: 1-3

If loss increases or becomes NaN, try:
- Lowering learning rate
- Reducing batch size
- Checking data for issues

## Step 5: Generate Text

After training, generate text:

```python
import torch
from src.models.gpt import GPTModel
from src.models.config import GPTConfig

# Load model
config = GPTConfig()
model = GPTModel(config)
model.load_state_dict(torch.load("checkpoints/best_model.pt")['model_state_dict'])
model.eval()

# Generate
input_ids = tokenizer.encode("Once upon a")
input_ids = torch.tensor([input_ids])

with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=50)

print(tokenizer.decode(output[0]))
```

## Understanding the Training Output

### What the Model Learns

During pre-training, the model learns:
1. **Vocabulary patterns:** Which words commonly follow others
2. **Grammar:** Syntactic structures
3. **Reasoning:** Logical connections in text
4. **World knowledge:** Facts from training data

### Evaluation Metrics

**Perplexity:** Measures how surprised the model is by the test data

```
Perplexity = exp(average loss)
```

Lower perplexity = better model (more confident, correct predictions)

## Troubleshooting

### Out of Memory (OOM)

If you get CUDA out of memory errors:

1. Reduce `batch_size`
2. Reduce `max_seq_length`
3. Enable gradient checkpointing (future improvement)
4. Use smaller model initially

### Training is Too Slow

1. Use GPU instead of CPU
2. Increase `num_workers` in DataLoader
3. Use mixed precision training
4. Consider using flash attention

### Loss Not Decreasing

1. Check data format (one line per sample)
2. Verify learning rate is appropriate
3. Ensure model is receiving gradients
4. Try longer training

## Next Steps

- **[Fine-tuning](finetuning.md)**: Adapt your pre-trained model
- **[Evaluation](evaluation.md)**: Measure model quality
- **[Model Optimizations](../improvements/model-optimizations.md)**: Speed up training
