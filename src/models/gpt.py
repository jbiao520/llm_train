"""
GPT Language Model

This module implements the complete GPT (Generative Pre-trained Transformer) model,
which consists of:
1. Token embeddings (mapping token IDs to dense vectors)
2. Position embeddings (adding positional information)
3. Transformer blocks (self-attention + feed-forward)
4. Final layer norm
5. Language model head (projecting to vocabulary)

The model can be used for:
- Pre-training: Training from scratch on next-token prediction
- Fine-tuning: Adapting to downstream tasks
- Inference: Generating text autoregressively
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel  # We'll also provide wrapper to use pretrained

from .config import GPTConfig, get_gpt_config
from .block import Transformer


class GPTEmbedding(nn.Module):
    """
    Combined Token and Position Embeddings.

    Embeddings map discrete token IDs to dense vectors that the model can process.
    We use separate embeddings for:
    - Token embeddings: Each token gets a unique vector
    - Position embeddings: Each position gets a unique vector

    The final embedding is the sum: token_embedding + position_embedding

    Design choices:
    - Learnable embeddings (vs. sinusoidal/relative positional encodings)
    - Standard embedding dimension = hidden_size
    - Dropout on combined embeddings
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Token embeddings: vocab_size -> hidden_size
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )

        # Position embeddings: max_position -> hidden_size
        # Unlike some models that use sinusoidal positions, GPT uses learnable
        self.position_embedding = nn.Embedding(
            config.max_position_embeddings,
            config.hidden_size,
        )

        # Dropout for regularization
        self.embed_dropout = nn.Dropout(config.hidden_dropout_prob)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """
        Initialize embedding weights.

        Following GPT-2 initialization:
        - Embeddings initialized with normal distribution
        - std = 0.02 (config.initializer_range)
        """
        nn.init.normal_(self.token_embedding.weight, std=self.config.initializer_range)
        nn.init.normal_(self.position_embedding.weight, std=self.config.initializer_range)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute embeddings for input tokens.

        Args:
            input_ids: Token IDs (batch, seq_len)
            position_ids: Optional position indices (batch, seq_len)

        Returns:
            embeddings: Combined token + position embeddings (batch, seq_len, hidden_size)
        """
        batch_size, seq_len = input_ids.size()

        # Get token embeddings
        # (batch, seq_len) -> (batch, seq_len, hidden_size)
        token_embeds = self.token_embedding(input_ids)

        # Get position embeddings
        # If position_ids not provided, create from 0 to seq_len-1
        if position_ids is None:
            position_ids = torch.arange(
                seq_len, dtype=torch.long, device=input_ids.device
            )
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # (batch, seq_len) -> (batch, seq_len, hidden_size)
        position_embeds = self.position_embedding(position_ids)

        # Combine: token + position
        embeddings = token_embeds + position_embeds

        # Apply dropout
        embeddings = self.embed_dropout(embeddings)

        return embeddings


class GPTLMHead(nn.Module):
    """
    Language Model Head.

    Projects the final hidden states to vocabulary logits for next-token prediction.
    In GPT, this is a linear layer WITHOUT bias (as per original implementation).

    This is also known as "tie-ing weights" with the input embeddings:
    - The output projection uses the same weights as token_embedding.T
    - This reduces parameters and improves training
    """

    def __init__(self, config: GPTConfig, embedding_layer: nn.Embedding = None):
        super().__init__()
        self.config = config

        # If embedding layer provided, tie weights
        if embedding_layer is not None:
            # Share weights between embedding and output projection
            # This is called "weight tying" and reduces parameters
            self.lm_head = lambda x: F.linear(x, embedding_layer.weight.T)
            self._tie_weights = True
        else:
            # Separate linear projection
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self._tie_weights = False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Project hidden states to vocabulary logits.

        Args:
            hidden_states: Hidden states (batch, seq_len, hidden_size)

        Returns:
            logits: Next-token logits (batch, seq_len, vocab_size)
        """
        return self.lm_head(hidden_states)


class GPTModel(nn.Module):
    """
    Complete GPT Language Model.

    Architecture:
        Input Tokens -> Token Embeddings + Position Embeddings
            -> Transformer Blocks (causal self-attention + FFN)
            -> LayerNorm
            -> Linear Head (vocabulary projection)
        Output: Logits for next-token prediction

    For training (next-token prediction):
        - Input: token_ids at positions 0 to n-1
        - Target: token_ids at positions 1 to n
        - We predict next token given previous context

    For generation:
        - Autoregressively generate one token at a time
        - Use KV cache for efficiency
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Embeddings layer
        self.embed_tokens = GPTEmbedding(config)

        # Transformer blocks
        self.transformer = Transformer(config)

        # Language model head (tied weights with embeddings)
        self.lm_head = GPTLMHead(config, self.embed_tokens.token_embedding)

        # Tie weights if configured (optional - can be disabled for some tasks)
        if config.hidden_size != config.vocab_size:
            # If sizes differ, can't tie weights
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """
        Initialize model weights.

        Applies different initialization strategies based on layer type:
        - Linear layers: Scaled normal initialization
        - Layer norms: All ones (default)
        - Embeddings: Normal distribution
        """
        if isinstance(module, nn.Linear):
            # Linear projection: scaled normal
            # Scale by sqrt(1/n) where n is fan-in
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            # Embeddings: normal distribution
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            # Layer norm: all ones and zeros
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple] = None,
        use_cache: bool = False,
    ) -> dict:
        """
        Forward pass through GPT model.

        Args:
            input_ids: Input token IDs (batch, seq_len)
            attention_mask: Attention mask (batch, seq_len)
            position_ids: Position indices (batch, seq_len)
            labels: Labels for language modeling loss (batch, seq_len)
            past_key_values: KV cache for generation
            use_cache: Whether to return KV cache

        Returns:
            Dictionary containing:
                - logits: Model predictions (batch, seq_len, vocab_size)
                - loss: Language modeling loss (if labels provided)
                - past_key_values: KV cache for generation (if use_cache=True)
        """
        # Get sequence length
        seq_len = input_ids.size(1)

        # Get embeddings
        hidden_states = self.embed_tokens(input_ids, position_ids)

        # Forward through transformer
        hidden_states, present = self.transformer(
            hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        # Get logits
        logits = self.lm_head(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # For causal LM, we shift logits and labels
            # Shift logits: (batch, seq_len-1, vocab_size)
            shift_logits = logits[..., :-1, :].contiguous()
            # Shift labels: (batch, seq_len-1)
            shift_labels = labels[..., 1:].contiguous()

            # Compute cross-entropy loss
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1)
            )

        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": present,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        do_sample: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.

        Args:
            input_ids: Prompt tokens (batch, prompt_len)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (lower = more deterministic)
            top_k: Top-k sampling (0 = disabled)
            top_p: Nucleus sampling threshold (1.0 = disabled)
            do_sample: Whether to sample (vs greedy)
            attention_mask: Attention mask for prompt

        Returns:
            Generated tokens including prompt
        """
        self.eval()

        # Generate tokens
        for _ in range(max_new_tokens):
            # Crop context if needed (for very long sequences)
            inputs = input_ids if input_ids.size(1) <= self.config.max_position_embeddings else input_ids[:, -self.config.max_position_embeddings:]

            # Forward pass
            outputs = self.forward(
                inputs,
                attention_mask=attention_mask,
                use_cache=True,
            )

            logits = outputs["logits"]
            past_key_values = outputs["past_key_values"]

            # Get logits for last token
            next_token_logits = logits[:, -1, :] / temperature

            # Apply top-k filtering
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits = next_token_logits.masked_fill(indices_to_remove, float('-inf'))

            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits = next_token_logits.masked_fill(indices_to_remove, float('-inf'))

            # Sample or greedy
            if do_sample:
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)

            # Update attention mask for new token
            if attention_mask is not None:
                attention_mask = torch.cat([
                    attention_mask,
                    torch.ones(attention_mask.size(0), 1, device=attention_mask.device)
                ], dim=1)

        return input_ids


# Import F for the tied weights case
import torch.nn.functional as F


# =============================================================================
# FUTURE LEARNING: Areas for Improvement
# =============================================================================

"""
TODO: [Future Learning] Add Flash Attention support
      Currently uses standard attention. Flash Attention (FlashAttention-2)
      provides O(N) memory complexity instead of O(N²), enabling longer
      sequences. Implement using torch.nn.functional.scaled_dot_product_attention.

TODO: [Future Learning] Implement RoPE (Rotary Position Embedding)
      Replace learnable position embeddings with RoPE for better
      extrapolation to longer sequences. See: https://arxiv.org/abs/2104.09864

TODO: [Future Learning] Add Gradient Checkpointing
      For long sequences, add gradient checkpointing to trade compute for memory.
      Use torch.utils.checkpoint.checkpoint in the forward pass.

TODO: [Future Learning] Support for GQA (Grouped Query Attention)
      Reduce KV cache size during inference by sharing K,V across heads.
      See: https://arxiv.org/abs/2305.13245

TODO: [Future Learning] Implement Zoomed Attention / ALiBi
      For better length extrapolation without positional embeddings.
      See: https://arxiv.org/abs/2203.16634

TODO: [Future Learning] Add Support for Quantization
      Implement INT8/INT4 quantization for deployment.
      See: GPTQ, AWQ, or GGML/llama.cpp approaches.
"""
