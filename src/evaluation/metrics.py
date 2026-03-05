"""
Evaluation Module

Utilities for evaluating trained language models:
- Perplexity calculation
- Text generation
- Custom metrics
"""

import math
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


def compute_perplexity(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Compute perplexity on a dataset.

    Perplexity = exp(loss)
    Lower perplexity = better model

    Args:
        model: Language model
        dataloader: Data loader with batches
        device: Device to run on

    Returns:
        Dictionary with perplexity and loss
    """
    model.eval()
    total_loss = 0.0
    num_tokens = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Computing perplexity"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            # Compute loss
            # Shift for causal LM: predict next token
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous()

            # Cross-entropy loss
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            )

            # Mask padding tokens
            loss = loss.view(shift_labels.size()) * shift_mask
            total_loss += loss.sum().item()
            num_tokens += shift_mask.sum().item()

    # Compute metrics
    avg_loss = total_loss / num_tokens
    perplexity = math.exp(avg_loss)

    return {
        "perplexity": perplexity,
        "loss": avg_loss,
        "num_tokens": num_tokens,
    }


class TextGenerator:
    """
    Text generation utility for trained models.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: AutoTokenizer,
        device: str = "cuda",
    ):
        """Initialize generator."""
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
        repetition_penalty: float = 1.0,
    ) -> str:
        """
        Generate text from prompt.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling
            do_sample: Whether to sample
            repetition_penalty: Penalty for repeating tokens

        Returns:
            Generated text
        """
        # Tokenize prompt
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        # Generate
        output = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # Decode
        generated_text = self.tokenizer.decode(output[0], skip_special_tokens=True)

        return generated_text

    def generate_batch(
        self,
        prompts: List[str],
        **kwargs,
    ) -> List[str]:
        """Generate text for multiple prompts."""
        return [self.generate(p, **kwargs) for p in prompts]


class Evaluator:
    """
    Comprehensive model evaluator.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: AutoTokenizer,
        device: str = "cuda",
    ):
        """Initialize evaluator."""
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.generator = TextGenerator(model, tokenizer, device)

    def evaluate(
        self,
        dataloader: Optional[DataLoader] = None,
        test_prompts: Optional[List[str]] = None,
    ) -> Dict:
        """
        Run full evaluation.

        Args:
            dataloader: Optional data loader for perplexity
            test_prompts: Optional prompts for generation

        Returns:
            Dictionary with evaluation results
        """
        results = {}

        # Compute perplexity if dataloader provided
        if dataloader:
            perplexity_results = compute_perplexity(
                self.model, dataloader, self.device
            )
            results["perplexity"] = perplexity_results["perplexity"]
            results["loss"] = perplexity_results["loss"]

        # Generate samples if prompts provided
        if test_prompts:
            samples = []
            for prompt in test_prompts:
                generated = self.generator.generate(prompt, max_new_tokens=100)
                samples.append({
                    "prompt": prompt,
                    "generated": generated,
                })
            results["samples"] = samples

        return results

    def evaluate_on_dataset(
        self,
        dataset,
        batch_size: int = 8,
    ) -> Dict:
        """
        Evaluate on a dataset.

        Args:
            dataset: Dataset to evaluate on
            batch_size: Batch size

        Returns:
            Evaluation results
        """
        from src.data.collator import DataCollatorForLanguageModeling

        collator = DataCollatorForLanguageModeling(self.tokenizer)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
        )

        return self.evaluate(dataloader=dataloader)


def main():
    """Example usage."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--data", type=str, required=True)
    args = parser.parse_args()

    # Load model
    model = AutoModelForCausalLM.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Evaluate
    evaluator = Evaluator(model, tokenizer, device)

    from src.data.dataset import TextDataset
    dataset = TextDataset(args.data, tokenizer, max_length=512)

    results = evaluator.evaluate_on_dataset(dataset)
    print(f"Perplexity: {results['perplexity']:.2f}")
    print(f"Loss: {results['loss']:.4f}")


if __name__ == "__main__":
    main()
