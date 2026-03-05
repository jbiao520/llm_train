"""
DPO (Direct Preference Optimization) Trainer

DPO is a simpler alternative to RLHF that directly optimizes on preference data.

Key idea:
Instead of training a separate reward model and using PPO, DPO directly optimizes
the policy to maximize the probability of chosen responses over rejected ones.

Loss function:
L = -log(sigmoid(β * (log π(y_c|x) - log π(y_r|x))))

Where:
- π is the policy model
- y_c is the chosen response
- y_r is the rejected response
- β is a temperature parameter

This is equivalent to the binary cross-entropy loss on preference pairs.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.data.dataset import PreferenceDataset
from src.data.collator import DataCollatorForPreference
from src.utils.logger import TrainingLogger, MetricTracker
from src.utils.grad_utils import clip_grad_norm_


class DPOTrainer:
    """
    DPO trainer for direct preference optimization.
    """

    def __init__(self, config, output_dir="outputs/dpo"):
        """Initialize DPO trainer."""
        self.config = config
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._setup_models()
        self._setup_data()
        self._setup_optimizer()
        self._setup_logger()

    def _setup_models(self):
        """Setup policy and reference models."""
        model_config = self.config.get("model", {})
        dpo_config = self.config.get("dpo", {})
        hf_name = model_config.get("hf_model_name", "gpt2")

        # Policy model (the one being trained)
        self.policy = AutoModelForCausalLM.from_pretrained(hf_name)
        self.policy.to(self.device)

        # Reference model (frozen)
        self.use_ref = not dpo_config.get("reference_free", False)
        if self.use_ref:
            self.ref_model = AutoModelForCausalLM.from_pretrained(hf_name)
            self.ref_model.to(self.device)
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad = False
        else:
            self.ref_model = None

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(hf_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _setup_data(self):
        """Setup data loaders."""
        data_config = self.config.get("data", {})
        train_file = data_config.get("train_file")
        val_file = data_config.get("val_file")
        batch_size = self.config.get("training", {}).get("batch_size", 4)

        if train_file:
            self.train_dataset = PreferenceDataset(
                train_file,
                self.tokenizer,
                max_prompt_length=data_config.get("max_prompt_length", 256),
                max_response_length=data_config.get("max_response_length", 256),
            )
            print(f"Train dataset: {len(self.train_dataset)} examples")
        else:
            self.train_dataset = None

        if val_file:
            self.val_dataset = PreferenceDataset(
                val_file,
                self.tokenizer,
                max_prompt_length=data_config.get("max_prompt_length", 256),
                max_response_length=data_config.get("max_response_length", 256),
            )
        else:
            self.val_dataset = None

        collator = DataCollatorForPreference(self.tokenizer)

        if self.train_dataset:
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collator,
            )

        if self.val_dataset:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collator,
            )

    def _setup_optimizer(self):
        """Setup optimizer."""
        train_config = self.config.get("training", {})
        lr = train_config.get("learning_rate", 1e-5)

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=lr,
            weight_decay=0.01,
        )

    def _setup_logger(self):
        """Setup logger."""
        self.logger = TrainingLogger(
            log_dir="logs/dpo",
            name="dpo",
        )
        self.metric_tracker = MetricTracker()

    def get_log_probs(self, model, input_ids, attention_mask):
        """
        Get log probabilities from model.

        Args:
            model: Language model
            input_ids: Input token IDs
            attention_mask: Attention mask

        Returns:
            Log probabilities for each token
        """
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        # Get logits
        logits = outputs.logits

        # Compute log probabilities
        # Use log_softmax for numerical stability
        log_probs = F.log_softmax(logits, dim=-1)

        # Get log prob for each token (shifted)
        # For next-token prediction, we need log prob of token i given token i-1
        # Shift by 1: log_probs[:, :-1] corresponds to predicting token i+1 given i
        # But we need log_probs for actual tokens, so we use gather

        # For simplicity: get log prob for the actual next tokens
        # Shift labels by 1 to align with logits
        return log_probs

    def dpo_loss(self, batch):
        """
        Compute DPO loss.

        L = -E[log(sigmoid(β * (log_π(y_c) - log_π(y_r))))]

        Args:
            batch: Batch with chosen and rejected responses

        Returns:
            Loss and metrics
        """
        dpo_config = self.config.get("dpo", {})
        beta = dpo_config.get("beta", 0.1)

        # Get prompt and responses
        prompt_ids = batch["prompt_input_ids"].to(self.device)
        prompt_mask = batch["prompt_attention_mask"].to(self.device)

        chosen_ids = batch["chosen_input_ids"].to(self.device)
        chosen_mask = batch["chosen_attention_mask"].to(self.device)

        rejected_ids = batch["rejected_input_ids"].to(self.device)
        rejected_mask = batch["rejected_attention_mask"].to(self.device)

        # Compute log probabilities for policy
        chosen_outputs = self.policy(chosen_ids, attention_mask=chosen_mask)
        rejected_outputs = self.policy(rejected_ids, attention_mask=rejected_mask)

        # Get log probs (shifted for next-token prediction)
        chosen_log_probs = F.log_softmax(chosen_outputs.logits, dim=-1)[:, :-1, :]
        rejected_log_probs = F.log_softmax(rejected_outputs.logits, dim=-1)[:, :-1, :]

        # Get the actual token probs at each position
        chosen_next_token = chosen_ids[:, 1:]  # Shift by 1
        rejected_next_token = rejected_ids[:, 1:]

        # Gather log probs for actual tokens
        chosen_log_prob = torch.gather(
            chosen_log_probs, 2, chosen_next_token.unsqueeze(-1)
        ).squeeze(-1)

        rejected_log_prob = torch.gather(
            rejected_log_probs, 2, rejected_next_token.unsqueeze(-1)
        ).squeeze(-1)

        # Mask padding tokens
        chosen_mask = chosen_mask[:, 1:]
        rejected_mask = rejected_mask[:, 1:]

        # Sum log probs over sequence
        chosen_log_prob = (chosen_log_prob * chosen_mask).sum(dim=-1)
        rejected_log_prob = (rejected_log_prob * rejected_mask).sum(dim=-1)

        # Compute reference log probs if using reference model
        if self.use_ref and self.ref_model is not None:
            with torch.no_grad():
                chosen_ref_outputs = self.ref_model(chosen_ids, attention_mask=chosen_mask)
                rejected_ref_outputs = self.ref_model(rejected_ids, attention_mask=rejected_mask)

                chosen_ref_log_probs = F.log_softmax(chosen_ref_outputs.logits, dim=-1)[:, :-1, :]
                rejected_ref_log_probs = F.log_softmax(rejected_ref_outputs.logits, dim=-1)[:, :-1, :]

                chosen_ref_log_prob = torch.gather(
                    chosen_ref_log_probs, 2, chosen_next_token.unsqueeze(-1)
                ).squeeze(-1)
                rejected_ref_log_prob = torch.gather(
                    rejected_ref_log_probs, 2, rejected_next_token.unsqueeze(-1)
                ).squeeze(-1)

                chosen_ref_log_prob = (chosen_ref_log_prob * chosen_mask).sum(dim=-1)
                rejected_ref_log_prob = (rejected_ref_log_prob * rejected_mask).sum(dim=-1)

            # Use the difference
            chosen_log_prob = chosen_log_prob - chosen_ref_log_prob
            rejected_log_prob = rejected_log_prob - rejected_ref_log_prob

        # DPO loss: -log(sigmoid(beta * (chosen - rejected)))
        # Equivalent to BCE with logits = beta * (chosen - rejected)
        logits = beta * (chosen_log_prob - rejected_log_prob)

        # Binary cross-entropy loss
        # Target is 1 (chosen should have higher probability)
        loss = F.binary_cross_entropy_with_logits(
            logits,
            torch.ones_like(logits),
        )

        # Compute accuracy (chosen should have higher prob)
        accuracy = (chosen_log_prob > rejected_log_prob).float().mean()

        return loss, accuracy

    def train_step(self, batch):
        """Single training step."""
        self.optimizer.zero_grad()

        loss, accuracy = self.dpo_loss(batch)

        loss.backward()
        clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        return {"loss": loss.item(), "accuracy": accuracy.item()}

    def train(self):
        """Run DPO training."""
        train_config = self.config.get("training", {})
        num_epochs = train_config.get("num_epochs", 3)
        log_interval = 10

        if not self.train_loader:
            print("No training data")
            return

        for epoch in range(num_epochs):
            self.policy.train()
            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}")

            for batch_idx, batch in enumerate(progress_bar):
                metrics = self.train_step(batch)
                self.metric_tracker.update(metrics)

                if (batch_idx + 1) % log_interval == 0:
                    avg_metrics = self.metric_tracker.get_average()
                    self.logger.log_metrics(avg_metrics, epoch * len(self.train_loader) + batch_idx, prefix="train")
                    self.metric_tracker.reset()

                progress_bar.set_postfix(metrics)

        self.logger.info("DPO training completed!")
        self.logger.close()


def main():
    """Entry point."""
    import yaml
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/dpo.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    trainer = DPOTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
