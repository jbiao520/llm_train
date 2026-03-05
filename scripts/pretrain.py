#!/usr/bin/env python3
"""
Pre-training Entry Point

Usage:
    python scripts/pretrain.py --config configs/pretraining.yaml
    python scripts/pretrain.py --config configs/pretraining.yaml --resume
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Pre-train GPT model")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/pretraining.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Handle base config inheritance
    if "_base_" in config:
        base_path = config["_base_"]
        base_config_path = Path(config_path).parent / base_path
        with open(base_config_path) as f:
            base_config = yaml.safe_load(f)
        # Merge configs (current overrides base)
        config = merge_configs(base_config, config)
        del config["_base_"]

    return config


def merge_configs(base: dict, override: dict) -> dict:
    """Recursively merge two configs."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result


def main():
    """Main entry point."""
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Override output directory if specified
    if args.output_dir:
        config["output"]["checkpoint_dir"] = args.output_dir
        config["output"]["log_dir"] = f"{args.output_dir}/logs"

    # Check for resume
    if args.resume:
        checkpoint_dir = config["output"].get("checkpoint_dir", "outputs/pretraining/checkpoints")
        from src.utils.checkpoint import find_latest_checkpoint

        latest = find_latest_checkpoint(checkpoint_dir)
        if latest:
            config["resume"]["checkpoint_path"] = latest
            print(f"Resuming from: {latest}")
        else:
            print("No checkpoint found, starting from scratch")

    # Print config
    print("=" * 50)
    print("Pre-training Configuration")
    print("=" * 50)
    print(f"Config: {args.config}")
    print(f"Model: {config['model']['name']}")
    print(f"Hidden size: {config['model']['hidden_size']}")
    print(f"Layers: {config['model']['num_hidden_layers']}")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Learning rate: {config['training']['learning_rate']}")
    print(f"Epochs: {config['training']['num_epochs']}")
    print("=" * 50)

    # Run training
    from src.pretraining.trainer import PreTrainer

    output_dir = args.output_dir or config["output"].get("run_name", "pretraining")
    trainer = PreTrainer(config, output_dir=output_dir)
    trainer.train()


if __name__ == "__main__":
    main()
