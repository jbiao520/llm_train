#!/usr/bin/env python3
"""Fine-tuning entry point."""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml
import argparse


def main():
    parser = argparse.ArgumentParser(description="Fine-tune GPT model")
    parser.add_argument("--config", type=str, default="configs/finetuning.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    from src.finetuning.trainer import FineTuner
    trainer = FineTuner(config)
    trainer.train()


if __name__ == "__main__":
    main()
