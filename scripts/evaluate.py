#!/usr/bin/env python3
"""Evaluation entry point."""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.data.dataset import TextDataset
from src.evaluation.metrics import Evaluator


def main():
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()

    # Load dataset
    print(f"Loading data: {args.data}")
    dataset = TextDataset(args.data, tokenizer, max_length=args.max_length)
    print(f"Dataset size: {len(dataset)}")

    # Evaluate
    print("Evaluating...")
    evaluator = Evaluator(model, tokenizer, device)
    results = evaluator.evaluate_on_dataset(dataset, batch_size=args.batch_size)

    print("\n=== Results ===")
    print(f"Perplexity: {results['perplexity']:.2f}")
    print(f"Loss: {results['loss']:.4f}")


if __name__ == "__main__":
    main()
