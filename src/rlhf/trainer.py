"""
RLHF (Reinforcement Learning from Human Feedback) Trainer

RLHF aligns models with human preferences using:
1. Supervised Fine-Tuning (SFT): Fine-tune on human-written responses
2. Reward Model: Train a model to predict human preferences
3. PPO: Fine-tune policy using PPO with reward model

This module implements the PPO training phase.

Key concepts:
- Policy: The model being trained
- Reference model: Frozen copy to compute KL penalty
- Reward model: Predicts human preferences
- PPO: Proximal Policy Optimization algorithm
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.data.dataset import PreferenceDataset
from src.data.collator import DataCollatorForPreference
from src.utils.logger import TrainingLogger, MetricTracker


class RLHFTrainer:
    """
    RLHF trainer using PPO algorithm.

    The training loop:
    1. Generate responses from prompts
    2. Get rewards from reward model
    3. Compute PPO loss and update policy
    """

    def __init__(self, config, output_dir="outputs/rlhf"):
        """Initialize RLHF trainer."""
        self.config = config
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._setup_models()
        self._setup_data()
        self._setup_optimizer()
        self._setup_logger()

    def _setup_models(self):
        """Setup policy, reference, and reward models."""
        model_config = self.config.get("model", {})
        rlhf_config = self.config.get("rlhf", {})

        hf_name = model_config.get("hf_model_name", "gpt2")

        # Policy model (the one being trained)
        self.policy = AutoModelForCausalLM.from_pretrained(hf_name)
        self.policy.to(self.device)

        # Reference model (frozen, for KL penalty)
        self.ref_model = AutoModelForCausalLM.from_pretrained(hf_name)
        self.ref_model.to(self.device)
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False

        # Reward model
        reward_name = rlhf_config.get("reward_model_name")
        if reward_name:
            self.reward_model = AutoModelForCausalLM.from_pretrained(reward_name)
            self.reward_model.to(self.device)
            self.reward_model.eval()
            for param in self.reward_model.parameters():
                param.requires_grad = False
        else:
            # Use a simple reward model (initialized from policy)
            self.reward_model = AutoModelForCausalLM.from_pretrained(hf_name)
            self.reward_model.to(self.device)

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(hf_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _setup_data(self):
        """Setup data loaders."""
        data_config = self.config.get("data", {})
        train_file = data_config.get("train_file")
        val_file = data_config.get("val_file")
        batch_size = self.config.get("training", {}).get("batch_size", 2)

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
            log_dir="logs/rlhf",
            name="rlhf",
        )
        self.metric_tracker = MetricTracker()

    def compute_reward(self, input_ids, attention_mask):
        """
        Compute reward for generated text.

        Simple reward: use last token logits as reward signal.
        In practice, use a trained reward model.
        """
        with torch.no_grad():
            outputs = self.reward_model(input_ids=input_ids, attention_mask=attention_mask)
            # Use the logit of the last non-padding token as reward
            rewards = outputs.logits[:, -1, :].max(dim=-1)[0]
        return rewards

    def compute_kl_penalty(self, log_probs, ref_log_probs):
        """
        Compute KL divergence penalty.

        KL(Policy || Reference) prevents the policy from drifting too far.
        """
        kl = F.kl_div(ref_log_probs, log_probs, reduction="batchmean")
        return kl

    def ppo_step(self, batch):
        """
        Single PPO update step.

        PPO Loss = E[r_t * A_t] - c * KL(π || π_old) + β * Entropy
        where r_t = clip(π(a|s)/π_old(a|s), 1-ε, 1+ε) * A_t
        """
        rlhf_config = self.config.get("rlhf", {})
        ppo_eps = rlhf_config.get("ppo_clip_eps", 0.2)
        kl_coef = 0.1  # KL penalty coefficient

        # Get prompts
        prompt_input_ids = batch["prompt_input_ids"].to(self.device)
        prompt_mask = batch["prompt_attention_mask"].to(self.device)

        # Generate responses
        gen_config = self.config.get("rlhf", {})
        with torch.no_grad():
            outputs = self.policy.generate(
                prompt_input_ids,
                max_new_tokens=gen_config.get("gen_max_length", 100),
                temperature=gen_config.get("gen_temperature", 1.0),
                top_p=gen_config.get("gen_top_p", 0.9),
                do_sample=gen_config.get("do_sample", True),
            )

        # Compute rewards
        rewards = self.compute_reward(outputs, None)

        # For simplicity, this is a simplified version
        # Full PPO implementation would be more complex

        # Compute loss (simplified)
        loss = -rewards.mean()

        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {"loss": loss.item(), "reward": rewards.mean().item()}

    def train(self):
        """Run RLHF training."""
        train_config = self.config.get("training", {})
        rlhf_config = self.config.get("rlhf", {})
        num_epochs = train_config.get("num_epochs", 3)
        ppo_epochs = rlhf_config.get("ppo_epochs", 4)

        if not self.train_loader:
            print("No training data")
            return

        for epoch in range(num_epochs):
            self.policy.train()

            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}")

            for batch in progress_bar:
                # PPO updates
                for _ in range(ppo_epochs):
                    metrics = self.ppo_step(batch)
                    self.metric_tracker.update(metrics)

                # Logging
                avg_metrics = self.metric_tracker.get_average()
                progress_bar.set_postfix(avg_metrics)

            self.metric_tracker.reset()

        self.logger.info("RLHF training completed!")
        self.logger.close()


def main():
    """Entry point."""
    import yaml
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/rlhf.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    trainer = RLHFTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
