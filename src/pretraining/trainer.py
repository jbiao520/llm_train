"""
Pre-training Training Loop

This module implements the training loop for pre-training a causal language model
from scratch on raw text data.

Key steps in pre-training:
1. Load and preprocess text data
2. Tokenize sequences
3. Train with next-token prediction loss
4. Periodically evaluate on validation set
5. Save checkpoints

The loss function is cross-entropy on next-token prediction:
- Input: tokens 0 to n-1
- Target: tokens 1 to n (shifted by 1)
- Loss: -log(p(token_i | tokens_0 to i-1))
"""

import os
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from src.data.dataset import TextDataset, ConcatenatedDataset
from src.data.collator import DataCollatorForLanguageModeling
from src.models.config import get_gpt_config
from src.models.gpt import GPTModel
from src.utils.scheduler import get_scheduler
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.logger import TrainingLogger, MetricTracker
from src.utils.grad_utils import clip_grad_norm_
from src.utils.early_stopping import EarlyStopping


class PreTrainer:
    """
    Pre-trainer for causal language models.

    Handles:
    - Model initialization
    - Data loading
    - Training loop
    - Evaluation
    - Checkpointing
    """

    def __init__(
        self,
        config: Dict,
        output_dir: str = "outputs/pretraining",
    ):
        """
        Initialize pre-trainer.

        Args:
            config: Training configuration
            output_dir: Output directory
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Initialize components
        self._setup_model()
        self._setup_tokenizer()
        self._setup_data()
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_logger()

    def _setup_model(self):
        """Initialize model."""
        model_config = self.config.get("model", {})
        model_name = model_config.get("name", "gpt2")

        # Get model configuration
        self.model_config = get_gpt_config(model_name)

        # Override with custom config if provided
        for key in ["hidden_size", "num_hidden_layers", "num_attention_heads",
                    "intermediate_size", "vocab_size", "max_position_embeddings"]:
            if key in model_config:
                setattr(self.model_config, key, model_config[key])

        # Create model
        self.model = GPTModel(self.model_config)
        self.model.to(self.device)

        # Count parameters
        num_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Model: {num_params:,} parameters, {trainable_params:,} trainable")

    def _setup_tokenizer(self):
        """Initialize tokenizer."""
        model_name = self.config.get("model", {}).get("name", "gpt2")
        max_length = self.config.get("data", {}).get("max_seq_length", 1024)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.model_max_length = max_length

    def _setup_data(self):
        """Setup datasets and dataloaders."""
        data_config = self.config.get("data", {})
        train_file = data_config.get("train_file")
        val_file = data_config.get("val_file")
        max_length = data_config.get("max_seq_length", 1024)
        batch_size = self.config.get("training", {}).get("batch_size", 8)
        num_workers = data_config.get("num_workers", 2)
        use_concatenated = data_config.get("use_concatenated", False)

        # Create datasets
        if train_file and Path(train_file).exists():
            if use_concatenated:
                train_dataset = ConcatenatedDataset(
                    train_file, self.tokenizer, max_length
                )
            else:
                train_dataset = TextDataset(
                    train_file, self.tokenizer, max_length
                )
            print(f"Train dataset: {len(train_dataset)} examples")
        else:
            print(f"Warning: Train file not found: {train_file}")
            train_dataset = None

        if val_file and Path(val_file).exists():
            val_dataset = TextDataset(val_file, self.tokenizer, max_length)
            print(f"Val dataset: {len(val_dataset)} examples")
        else:
            val_dataset = None

        # Create dataloaders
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
        learning_rate = train_config.get("learning_rate", 5e-5)
        weight_decay = train_config.get("weight_decay", 0.01)

        # Separate params for weight decay (no bias or layer norm)
        no_decay = ["bias", "LayerNorm.weight", "layernorm.weight"]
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

        self.optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=learning_rate,
            betas=(train_config.get("adam_beta1", 0.9),
                   train_config.get("adam_beta2", 0.999)),
            eps=train_config.get("adam_epsilon", 1e-8),
        )

    def _setup_scheduler(self):
        """Setup learning rate scheduler."""
        train_config = self.config.get("training", {})
        num_epochs = train_config.get("num_epochs", 3)
        warmup_ratio = train_config.get("warmup_ratio", 0.1)

        # Calculate steps
        num_training_steps = len(self.train_loader) * num_epochs
        num_warmup_steps = int(num_training_steps * warmup_ratio)

        # Create scheduler
        lr_scheduler_type = train_config.get("lr_scheduler_type", "cosine")
        self.scheduler = get_scheduler(
            lr_scheduler_type,
            self.optimizer,
            num_warmup_steps,
            num_training_steps,
        )

    def _setup_logger(self):
        """Setup logger."""
        log_config = self.config.get("logging", {})
        output_config = self.config.get("output", {})

        self.logger = TrainingLogger(
            log_dir=output_config.get("log_dir", "logs/pretraining"),
            name=output_config.get("run_name", "pretraining"),
            use_tensorboard=output_config.get("use_tensorboard", True),
            use_wandb=output_config.get("use_wandb", False),
        )

        self.metric_tracker = MetricTracker()

    def train(self):
        """Run training loop."""
        train_config = self.config.get("training", {})
        checkpoint_config = self.config.get("checkpoint", {})
        logging_config = self.config.get("logging", {})

        num_epochs = train_config.get("num_epochs", 3)
        max_grad_norm = train_config.get("max_grad_norm", 1.0)
        log_interval = logging_config.get("log_interval", 10)
        save_interval = checkpoint_config.get("save_interval", 500)
        eval_interval = logging_config.get("eval_interval", 500)

        global_step = 0

        # Resume from checkpoint if specified
        resume_config = self.config.get("resume", {})
        if resume_config.get("checkpoint_path"):
            checkpoint = load_checkpoint(
                resume_config["checkpoint_path"],
                self.model,
                self.optimizer,
                self.scheduler,
            )
            global_step = checkpoint.get("step", 0)
            self.logger.info(f"Resumed from step {global_step}")

        # Training loop
        for epoch in range(num_epochs):
            self.model.train()
            epoch_loss = 0.0

            progress_bar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{num_epochs}",
            )

            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                # Forward pass
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch.get("labels"),
                )

                loss = outputs["loss"]

                # Scale loss for gradient accumulation
                grad_accum_steps = train_config.get("gradient_accumulation_steps", 1)
                loss = loss / grad_accum_steps

                # Backward pass
                loss.backward()

                # Update metrics
                self.metric_tracker.update({"loss": loss.item() * grad_accum_steps})

                # Optimizer step
                if (batch_idx + 1) % grad_accum_steps == 0:
                    # Clip gradients
                    clip_grad_norm_(self.model.parameters(), max_grad_norm)

                    # Optimizer step
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                    global_step += 1

                    # Logging
                    if global_step % log_interval == 0:
                        metrics = self.metric_tracker.get_average()
                        metrics["lr"] = self.scheduler.get_last_lr()[0]
                        self.logger.log_metrics(metrics, global_step, prefix="train")
                        self.metric_tracker.reset()

                    # Save checkpoint
                    if global_step % save_interval == 0:
                        save_checkpoint(
                            self.model,
                            self.optimizer,
                            self.scheduler,
                            epoch=epoch,
                            step=global_step,
                            checkpoint_dir=self.output_dir / "checkpoints",
                        )

                    # Evaluation
                    if global_step % eval_interval == 0 and self.val_loader:
                        val_metrics = self.evaluate()
                        self.logger.log_metrics(val_metrics, global_step, prefix="val")
                        self.model.train()

                # Update progress bar
                progress_bar.set_postfix({"loss": loss.item() * grad_accum_steps})

            # End of epoch
            epoch_loss = epoch_loss / len(self.train_loader)
            self.logger.info(f"Epoch {epoch + 1} completed, avg loss: {epoch_loss:.4f}")

            # Save epoch checkpoint
            save_checkpoint(
                self.model,
                self.optimizer,
                self.scheduler,
                epoch=epoch,
                step=global_step,
                checkpoint_dir=self.output_dir / "checkpoints",
                name=f"epoch_{epoch + 1}",
            )

        self.logger.info("Training completed!")
        self.logger.close()

    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set."""
        if not self.val_loader:
            return {}

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Evaluating"):
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch.get("labels"),
                )

                total_loss += outputs["loss"].item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        return {
            "loss": avg_loss,
            "perplexity": perplexity,
        }


def main():
    """Entry point for pre-training."""
    import yaml

    # Load config
    config_path = "configs/pretraining.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Create trainer and train
    trainer = PreTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()


# =============================================================================
# FUTURE LEARNING: Areas for Improvement
# =============================================================================

"""
TODO: [Future Learning] Mixed Precision Training
      Implement FP16/BF16 training using torch.cuda.amp.GradScaler and autocast.
      This provides ~2x speedup and ~2x memory reduction.

TODO: [Future Learning] Distributed Training (DDP)
      Implement DistributedDataParallel for multi-GPU training.
      Required for training larger models efficiently.

TODO: [Future Learning] DeepSpeed Integration
      Integrate DeepSpeed for advanced features:
      - ZeRO optimizer (reduce GPU memory)
      - Mixed precision training
      - Gradient checkpointing
      See: https://github.com/microsoft/DeepSpeed

TODO: [Future Learning] FSDP (Fully Sharded Data Parallel)
      For very large models that don't fit in single GPU memory.
      shards model parameters, gradients, and optimizer states.

TODO: [Future Learning] Advanced Optimizers
      Implement Lion or Sophia optimizers which can outperform AdamW
      on large language models.

TODO: [Future Learning] Learning Rate Schedule Tuning
      - Add layer-wise learning rate decay (LLRD)
      - Try different warmup strategies
      - Experiment with cosine with restarts

TODO: [Future Learning] Better Checkpointing
      - Save only best model based on validation loss
      - Implement distributed checkpoint saving
      - Add checkpoint for resuming from specific step

TODO: [Future Learning] Efficient Evaluation
      - Evaluate on sampled subset for faster iteration
      - Implement evaluation metrics beyond perplexity
      - Add generation quality evaluation

TODO: [Future Learning] Continuous Batching
      Instead of fixed batches, use dynamic batching where
      completed sequences are replaced with new ones immediately.
      Used in vLLM for higher throughput.
"""
