"""
Fine-tuning Training Loop

This module implements fine-tuning for adapting a pre-trained model to downstream tasks.

Two main approaches:
1. Full-parameter fine-tuning: Update all model parameters
2. LoRA (Low-Rank small train Adaptation): Addable matrices to specific layers

LoRA is more memory-efficient and popular for large models.
"""

import os
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.data.dataset import TextDataset
from src.data.collator import DataCollatorForLanguageModeling
from src.utils.scheduler import get_scheduler
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.logger import TrainingLogger, MetricTracker
from src.utils.grad_utils import clip_grad_norm_


class FineTuner:
    """
    Fine-tuner for adapting pre-trained models.

    Supports:
    - Full-parameter fine-tuning
    - LoRA fine-tuning (parameter-efficient)
    - Supervised fine-tuning (SFT)
    """

    def __init__(
        self,
        config: Dict,
        output_dir: str = "outputs/finetuning",
    ):
        """Initialize fine-tuner."""
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Initialize
        self._setup_model()
        self._setup_tokenizer()
        self._setup_data()
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_logger()

    def _setup_model(self):
        """Initialize model."""
        model_config = self.config.get("model", {})
        lora_config = self.config.get("lora", {})
        hf_name = model_config.get("hf_model_name", "gpt2")

        # Check if using LoRA
        self.use_lora = lora_config.get("enabled", True)

        if self.use_lora:
            # Try to use PEFT library for LoRA
            try:
                from peft import LoraConfig, get_peft_model, TaskType

                # Configure LoRA
                peft_config = LoraConfig(
                    r=lora_config.get("r", 8),
                    lora_alpha=lora_config.get("lora_alpha", 16),
                    lora_dropout=lora_config.get("lora_dropout", 0.05),
                    target_modules=lora_config.get("target_modules", ["c_attn", "c_proj"]),
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                )

                # Load base model
                self.base_model = AutoModelForCausalLM.from_pretrained(
                    hf_name,
                    torch_dtype=torch.float32,
                )

                # Apply LoRA
                self.model = get_peft_model(self.base_model, peft_config)
                self.model.print_trainable_parameters()

            except ImportError:
                print("PEFT not available, using full fine-tuning")
                self.use_lora = False
                self.model = AutoModelForCausalLM.from_pretrained(hf_name)
        else:
            # Full fine-tuning
            self.model = AutoModelForCausalLM.from_pretrained(hf_name)

        self.model.to(self.device)

    def _setup_tokenizer(self):
        """Initialize tokenizer."""
        model_config = self.config.get("model", {})
        max_length = self.config.get("data", {}).get("max_seq_length", 512)

        hf_name = model_config.get("hf_model_name", "gpt2")
        self.tokenizer = AutoTokenizer.from_pretrained(hf_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.model_max_length = max_length

    def _setup_data(self):
        """Setup datasets and dataloaders."""
        data_config = self.config.get("data", {})
        train_file = data_config.get("train_file")
        val_file = data_config.get("val_file")
        max_length = data_config.get("max_seq_length", 512)
        batch_size = self.config.get("training", {}).get("batch_size", 4)
        num_workers = data_config.get("num_workers", 2)

        # For SFT, we'd use a custom dataset format
        # This is simplified - just using TextDataset
        if train_file and Path(train_file).exists():
            train_dataset = TextDataset(train_file, self.tokenizer, max_length)
            print(f"Train dataset: {len(train_dataset)} examples")
        else:
            train_dataset = None
            print("Warning: Train file not found")

        if val_file and Path(val_file).exists():
            val_dataset = TextDataset(val_file, self.tokenizer, max_length)
            print(f"Val dataset: {len(val_dataset)} examples")
        else:
            val_dataset = None

        collator = DataCollatorForLanguageModeling(self.tokenizer)

        self.train_loader = None
        if train_dataset:
            self.train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                collate_fn=collator,
            )

        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=collator,
            )

    def _setup_optimizer(self):
        """Setup optimizer."""
        train_config = self.config.get("training", {})
        learning_rate = train_config.get("learning_rate", 3e-4)
        weight_decay = train_config.get("weight_decay", 0.01)

        if self.use_lora:
            # Only optimize LoRA parameters
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        else:
            # Full parameter optimization
            no_decay = ["bias", "LayerNorm.weight"]
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in self.model.named_parameters()
                              if not any(nd in n for nd in no_decay)],
                    "weight_decay": weight_decay,
                },
                {
                    "params": [p for n, p in self.model.named_parameters()
                              if any(nd in n for nd in no_decay)],
                    "weight_decay": 0.0,
                },
            ]
            self.optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=learning_rate)

    def _setup_scheduler(self):
        """Setup learning rate scheduler."""
        train_config = self.config.get("training", {})
        num_epochs = train_config.get("num_epochs", 5)
        warmup_ratio = train_config.get("warmup_ratio", 0.05)

        if self.train_loader:
            num_training_steps = len(self.train_loader) * num_epochs
            num_warmup_steps = int(num_training_steps * warmup_ratio)

            lr_scheduler_type = train_config.get("lr_scheduler_type", "cosine")
            self.scheduler = get_scheduler(
                lr_scheduler_type,
                self.optimizer,
                num_warmup_steps,
                num_training_steps,
            )
        else:
            self.scheduler = None

    def _setup_logger(self):
        """Setup logger."""
        output_config = self.config.get("output", {})

        self.logger = TrainingLogger(
            log_dir=output_config.get("log_dir", "logs/finetuning"),
            name=output_config.get("run_name", "finetuning"),
            use_tensorboard=output_config.get("use_tensorboard", True),
        )

        self.metric_tracker = MetricTracker()

    def train(self):
        """Run training loop."""
        train_config = self.config.get("training", {})
        checkpoint_config = self.config.get("checkpoint", {})
        logging_config = self.config.get("logging", {})

        num_epochs = train_config.get("num_epochs", 5)
        max_grad_norm = train_config.get("max_grad_norm", 1.0)
        log_interval = logging_config.get("log_interval", 5)
        save_interval = checkpoint_config.get("save_interval", 200)

        if not self.train_loader:
            print("No training data, skipping training")
            return

        global_step = 0

        for epoch in range(num_epochs):
            self.model.train()
            progress_bar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{num_epochs}",
            )

            for batch_idx, batch in enumerate(progress_bar):
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                # Forward pass
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch.get("labels"),
                )

                loss = outputs.loss

                # Gradient accumulation
                grad_accum_steps = train_config.get("gradient_accumulation_steps", 1)
                loss = loss / grad_accum_steps

                loss.backward()

                self.metric_tracker.update({"loss": loss.item() * grad_accum_steps})

                if (batch_idx + 1) % grad_accum_steps == 0:
                    clip_grad_norm_(self.model.parameters(), max_grad_norm)
                    self.optimizer.step()
                    if self.scheduler:
                        self.scheduler.step()
                    self.optimizer.zero_grad()

                    global_step += 1

                    if global_step % log_interval == 0:
                        metrics = self.metric_tracker.get_average()
                        if self.scheduler:
                            metrics["lr"] = self.scheduler.get_last_lr()[0]
                        self.logger.log_metrics(metrics, global_step, prefix="train")
                        self.metric_tracker.reset()

                    if global_step % save_interval == 0:
                        save_checkpoint(
                            self.model,
                            self.optimizer,
                            self.scheduler,
                            epoch=epoch,
                            step=global_step,
                            checkpoint_dir=self.output_dir / "checkpoints",
                        )

                    if global_step % logging_config.get("eval_interval", 200) == 0 and self.val_loader:
                        val_metrics = self.evaluate()
                        self.logger.log_metrics(val_metrics, global_step, prefix="val")
                        self.model.train()

                progress_bar.set_postfix({"loss": loss.item() * grad_accum_steps})

            save_checkpoint(
                self.model,
                self.optimizer,
                self.scheduler,
                epoch=epoch,
                step=global_step,
                checkpoint_dir=self.output_dir / "checkpoints",
                name=f"epoch_{epoch + 1}",
            )

        self.logger.info("Fine-tuning completed!")
        self.logger.close()

    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set."""
        if not self.val_loader:
            return {}

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch.get("labels"),
                )

                total_loss += outputs.loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        return {"loss": avg_loss, "perplexity": perplexity}


def main():
    """Entry point."""
    import yaml
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/finetuning.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    trainer = FineTuner(config)
    trainer.train()


if __name__ == "__main__":
    main()
