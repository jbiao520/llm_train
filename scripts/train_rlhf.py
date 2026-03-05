#!/usr/bin/env python3
"""RLHF training entry point."""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train with RLHF")
    parser.add_argument("--config", type=str, default="configs/rlhf.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    from src.rlhf.trainer import RLHFTrainer
    trainer = RLHFTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
