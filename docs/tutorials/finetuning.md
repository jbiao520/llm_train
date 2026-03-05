# Fine-tuning Tutorial

This tutorial shows how to fine-tune a pre-trained GPT model on your own data.

## What is Fine-tuning?

Fine-tuning adapts a pre-trained model to perform better on a specific task or domain. Instead of training from scratch, you start with a model that already understands language and refine it on your data.

**Why Fine-tune?**
- Leverage knowledge from pre-training
- Achieve better performance on specific tasks
- Customize model behavior/style

## Prerequisites

- A pre-trained model (from pre-training or download)
- Task-specific data
- GPU (recommended)

## Step 1: Prepare Your Data

Fine-tuning uses instruction-response format:

```json
{"prompt": "What is photosynthesis?", "response": "Photosynthesis is the process by which plants convert light energy into chemical energy, producing glucose and oxygen."}
{"prompt": "Summarize this: [text]", "response": "[summary]"}
{"prompt": "Translate to French: Hello", "response": "Bonjour"}
```

Save as JSONL (one JSON per line):

```bash
# Create fine-tuning data
mkdir -p data

cat > data/finetune.jsonl << 'EOF'
{"prompt": "What is machine learning?", "response": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed."}
{"prompt": "Define neural network:", "response": "A neural network is a computing system inspired by biological neural networks, consisting of interconnected nodes or neurons that process information."}
{"prompt": "Explain deep learning:", "response": "Deep learning is a subset of machine learning that uses multi-layer neural networks to learn hierarchical representations of data."}
EOF
```

### Data Format Options

**Simple prompt-response:**
```json
{"prompt": "Question?", "response": "Answer."}
```

**Instruction format:**
```json
{"prompt": "Instruction: Answer this.\nInput: What is X?\nOutput:", "response": "X is..."}
```

**System prompt format:**
```json
{"prompt": "You are a helpful assistant.\nUser: What is AI?\nAssistant:", "response": "Artificial intelligence is..."}
```

## Step 2: Configure Fine-tuning

Edit `configs/finetuning.yaml`:

```yaml
# Base config
_base_: "base.yaml"

# Fine-tuning specific settings
training:
  batch_size: 4
  gradient_accumulation_steps: 2
  learning_rate: 3.0e-4  # Higher than pre-training
  num_epochs: 3
  warmup_ratio: 0.1

# Model
model:
  name: "gpt2"
  hidden_size: 768
  # LoRA settings (optional)
  use_lora: true
  lora_r: 8
  lora_alpha: 16
  lora_dropout: 0.05

# Data
data:
  train_file: "data/finetune.jsonl"
  max_seq_length: 512
```

### Fine-tuning Methods

#### Full Parameter Fine-tuning

Updates all model parameters. More powerful but requires more GPU memory.

```yaml
model:
  use_lora: false
```

#### LoRA (Low-Rank Adaptation)

Updates only small adapter matrices. Memory efficient.

```yaml
model:
  use_lora: true
  lora_r: 8        # Rank of adaptation
  lora_alpha: 16   # Scaling factor
  lora_dropout: 0.05
```

**Future Learning:**
- When to use LoRA vs full fine-tuning
- LoRA hyperparameter tuning
- Other parameter-efficient methods (Adapters, Prefix Tuning)

### Key Parameters

| Parameter | Description | Fine-tuning Suggestion |
|-----------|-------------|------------------------|
| `learning_rate` | 5e-5 to 1e-4 | Higher than pre-training |
| `num_epochs` | 1-5 | Usually 2-3 sufficient |
| `batch_size` | Depends on GPU | Smaller if OOM |
| `use_lora` | Parameter efficient | Yes for limited GPU |

## Step 3: Run Fine-tuning

```bash
python scripts/finetune.py --config configs/finetuning.yaml
```

Expected output:

```
==================================================
Fine-tuning Configuration
==================================================
Config: configs/finetuning.yaml
Model: gpt2
Method: LoRA
Batch size: 4
Learning rate: 0.0003
Epochs: 3
==================================================
[Step 10/100] Loss: 1.23 | LR: 3.0e-05
...
```

## Step 4: Use Fine-tuned Model

After training, generate with your model:

```python
import torch
from transformers import GPT2Tokenizer
from src.models.gpt import GPTModel
from src.models.config import GPTConfig

# Load tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Load model
config = GPTConfig()
model = GPTModel(config)

# Load fine-tuned weights
checkpoint = torch.load("checkpoints/best_model.pt")
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Generate response
prompt = "What is machine learning?"
input_ids = tokenizer.encode(prompt, return_tensors='pt')

with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=100)

response = tokenizer.decode(output[0])
print(response)
```

## Understanding Fine-tuning

### What the Model Learns

Fine-tuning teaches the model:
1. **Task format:** How to respond to prompts
2. **Domain knowledge:** Specific information from your data
3. **Style:** Desired output style/tone

### Loss During Fine-tuning

Fine-tuning typically converges faster than pre-training because:
- Model already understands language
- Task-specific signal is stronger

### Overfitting

Watch for overfitting:
- Training loss decreases but validation loss increases
- Model starts memorizing training data

**Solutions:**
- Use more training data
- Reduce training epochs
- Add dropout
- Use LoRA

## Advanced: Multi-task Fine-tuning

Fine-tune on multiple tasks simultaneously:

```json
{"prompt": "Summarize: [text]", "response": "[summary]", "task": "summarization"}
{"prompt": "Translate English to French: [text]", "response": "[french]", "task": "translation"}
{"prompt": "Classify sentiment: [text]", "response": "positive/negative", "task": "classification"}
```

## Troubleshooting

### Poor Generation Quality

1. **More training data:** Try 100+ examples
2. **More epochs:** But watch for overfitting
3. **Adjust learning rate:** Try 1e-4 to 5e-5
4. **Check data format:** Ensure prompt/response clear

### Model Not Following Format

1. **Add more examples** with desired format
2. **Use instruction format** consistently
3. **Adjust max_new_tokens** for longer responses

### Memory Issues

1. Use LoRA (highly recommended)
2. Reduce batch size
3. Reduce max_seq_length

## Comparison: Pre-training vs Fine-tuning

| Aspect | Pre-training | Fine-tuning |
|--------|--------------|-------------|
| Purpose | Learn language from scratch | Adapt to specific task |
| Data | Millions of text lines | Thousands of examples |
| Duration | Days to weeks | Hours to days |
| Compute | Heavy | Moderate |

## Next Steps

- **[RLHF](rlhf.md)**: Align model with human preferences
- **[DPO](dpo.md)**: Simpler alignment technique
- **[Evaluation](evaluation.md)**: Measure fine-tuning quality
