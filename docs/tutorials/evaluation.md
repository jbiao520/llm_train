# Evaluation Tutorial

This tutorial covers evaluating your trained language models.

## Why Evaluation Matters

Evaluation helps you understand:
- Model quality and capabilities
- Progress during training
- Comparison with other models
- Areas needing improvement

## Evaluation Metrics

### Perplexity

Perplexity measures how well the model predicts text:

```
Perplexity = exp(average_cross_entropy_loss)
```

- **Lower is better**
- 10 = model is as uncertain as randomly guessing among 10 words
- 1 = perfect prediction

```python
import math

# From loss to perplexity
perplexity = math.exp(average_loss)
```

### Cross-Entropy Loss

The average log probability assigned to correct tokens:

```python
loss = -log_prob(correct_token)
avg_loss = sum(losses) / num_tokens
```

### Accuracy

Token-level accuracy:

```python
predictions = argmax(logits)
accuracy = (predictions == labels).mean()
```

## Step 1: Prepare Evaluation Data

Evaluation data format depends on the metric:

**For Perplexity:**
Plain text, one sentence per line (same as pre-training):

```
This is a test sentence.
Another evaluation example.
Machine learning is useful.
```

**For Generation Quality:**
Prompt-response pairs:

```json
{"prompt": "What is AI?", "expected": "Artificial intelligence is..."}
{"prompt": "Summarize this:", "expected": "Brief summary..."}
```

## Step 2: Run Evaluation

### Using the evaluation script:

```bash
python scripts/evaluate.py --model checkpoints/best_model.pt --data data/eval.txt
```

### Programmatic evaluation:

```python
import torch
from src.models.gpt import GPTModel
from src.models.config import GPTConfig

# Load model
model = GPTModel(config)
model.load_state_dict(torch.load("checkpoints/best_model.pt"))
model.eval()

# Compute perplexity on eval data
total_loss = 0
total_tokens = 0

with torch.no_grad():
    for batch in eval_dataloader:
        outputs = model(**batch)
        loss = outputs['loss']

        total_loss += loss.item() * batch['input_ids'].numel()
        total_tokens += batch['input_ids'].numel()

avg_loss = total_loss / total_tokens
perplexity = math.exp(avg_loss)

print(f"Perplexity: {perplexity:.2f}")
```

## Understanding Results

### Perplexity Interpretation

| Perplexity | Interpretation |
|------------|----------------|
| < 10 | Good language model |
| 10-20 | Decent |
| 20-50 | Poor |
| > 100 | Very poor |

For comparison:
- GPT-2 Small: ~15-20
- GPT-2 Medium: ~12-15
- GPT-2 Large: ~10-12

### What Perplexity Tells You

**Low perplexity = model is confident and accurate**

But consider:
- Does the model just memorize training data?
- Are evaluation examples similar to training data?

## Human Evaluation

Automated metrics don't capture everything. Human evaluation is important:

### Quality Dimensions

1. **Helpfulness** - Does it answer the user's question?
2. **Accuracy** - Is the information correct?
3. **Coherence** - Does it make logical sense?
4. **Safety** - No harmful content?

### Evaluation Methods

** pairwise comparison:**
- Show two model outputs
- Ask humans which is better

** Likert scale:**
- Rate output quality 1-5

** Specific criteria:**
- Check specific aspects (grammar, facts, etc.)

**Future Learning:**
- LLM-as-a-judge for automated evaluation
- Benchmarks: MMLU, HumanEval, TruthfulQA
- Evaluation frameworks

## Advanced Metrics

### BLEU/ROUGE (for generation)

```python
from nltk.translate.bleu_score import sentence_bleu

reference = ["this", "is", "a", "test"]
candidate = ["this", "is", "test"]

score = sentence_bleu([reference], candidate)
```

**Note:** These are better for translation/summarization than open-ended generation.

### Embedding-based Similarity

```python
from sklearn.metrics.pairwise import cosine_similarity

# Get embeddings for reference and candidate
ref_embedding = model.encode(reference)
cand_embedding = model.encode(candidate)

similarity = cosine_similarity([ref_embedding], [cand_embedding])
```

## Evaluating Fine-tuned Models

### Held-out Test Set

Always evaluate on data the model hasn't seen:

```python
# Split data
train_data, test_data = split(data, test_size=0.1)

# Train on train_data
# Evaluate on test_data
```

### Domain-specific Evaluation

If fine-tuned for a specific task:

```python
# Task-specific metrics
if task == "summarization":
    # Use ROUGE
elif task == "qa":
    # Use exact match
elif task == "chat":
    # Use human evaluation
```

## Continuous Evaluation

Track metrics over training:

```python
# Log to tensorboard or wandb
logger.log({
    "step": step,
    "train_loss": train_loss,
    "val_loss": val_loss,
    "val_perplexity": math.exp(val_loss),
})
```

This helps identify:
- When to stop training
- Overfitting
- Training issues

## Troubleshooting

### Perplexity Increases During Training

1. Learning rate too high
2. Gradient explosion
3. Data preprocessing issue

### Good Perplexity, Poor Generation

1. Model memorized training data
2. Perplexity doesn't capture generation quality
3. Use human evaluation

### Inconsistent Results

1. Use fixed seed
2. Average over multiple runs
3. Check data splits

## Code Reference

- Evaluation: `src/evaluation/metrics.py`
- Scripts: `scripts/evaluate.py`

## Best Practices

1. **Use held-out data** - Never evaluate on training data
2. **Track metrics over time** - Monitor progress
3. **Combine metrics** - Perplexity + human eval
4. **Compare models** - Baseline vs. improved
5. **Document results** - Track experiments

## Next Steps

- **[Configuration Guide](../configuration.md)**: Tune parameters
- **[Model Optimizations](../improvements/model-optimizations.md)**: Improve training
