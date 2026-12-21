# This contain our model architecture.

import torch
import torch.nn as nn
from models.attention import CausalSelfAttention
from models.mlp import SwiGLU


class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()

        # \(\epsilon\)
        self.eps = eps

        # Learnable scaling parameter \(\gamma\)
        self.weight = nn.Parameter(torch.ones(dim))


    def forward(self, x):

        # Calculate mean square
        rms = torch.mean(x * x, dim=-1, keepdim=True)

        # Normalize
        x_norm = x * torch.rsqrt(rms + self.eps)

        # Scale
        return x_norm * self.weight


class TransformerBlock(nn.Module):

    def __init__(self, hidden_dim=128, num_heads=4, intermediate_dim=512, max_seq_len=128):

        super().__init__()

        # Pre-attention normalization
        self.attention_norm = RMSNorm(hidden_dim)

        # Causal self-attention
        self.attention = CausalSelfAttention(hidden_dim=hidden_dim, num_heads=num_heads, max_seq_len=max_seq_len)

        # Pre-MLP normalization
        self.mlp_norm = RMSNorm(hidden_dim)

        # SwiGLU MLP
        self.mlp = SwiGLU(hidden_dim=hidden_dim, intermediate_dim=intermediate_dim)


    def forward(self, x, past_key_value=None, use_cache=False,
                cache_position=None,static_cache=False):

        # Attention input normalization
        norm_x = self.attention_norm(x)

        if use_cache:
            attn_out, present_key_value = self.attention(norm_x, past_key_value=past_key_value, use_cache=True,
                                                         cache_position=cache_position, static_cache=static_cache)
        else:
            attn_out = self.attention(norm_x)
            present_key_value = None

        # Residual connection
        x = x + attn_out

        # MLP
        x = x + self.mlp(self.mlp_norm(x))

        if use_cache:
            return x, present_key_value

        return x


class TinyTransformer(nn.Module):

    def __init__(self, vocab_size=1000, hidden_dim=128, num_heads=4, num_layers=2, 
                 intermediate_dim=512, max_seq_len=128):

        super().__init__()

        self.max_seq_len = max_seq_len

        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                intermediate_dim=intermediate_dim,
                max_seq_len=max_seq_len
            )
            for _ in range(num_layers)
        ])

        # Final normalization
        self.final_norm = RMSNorm(hidden_dim)

        # Language modeling head
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.token_embedding.weight
        # We're sharing the same weight matrix between the embedding layer and output projection.
        # This reduces the number of parameters and memory requirements.
    
    def allocate_static_cache(self, batch_size, max_cache_len, device=None, dtype=None):

        # Default device and dtype from model parameters
        param = next(self.parameters())

        device = device or param.device
        dtype = dtype or param.dtype

        head_dim = self.layers[0].attention.head_dim
        num_heads = self.layers[0].attention.num_heads

        # One K/V buffer pair for every transformer layer
        cache = []

        for _ in self.layers:

            k_cache = torch.zeros(batch_size, num_heads, max_cache_len, head_dim, device=device, dtype=dtype)
            v_cache = torch.zeros_like(k_cache)

            cache.append((k_cache, v_cache))

        return cache

    def forward(self, input_ids, past_key_values=None, use_cache=False,
                cache_position=None, static_cache=False):

        B, S = input_ids.shape

        # assert S <= self.max_seq_len

        # Token embedding
        x = self.token_embedding(input_ids)

        presents = []

        for i, layer in enumerate(self.layers):
            past_key_value = (None if past_key_values is None else past_key_values[i])


            if use_cache:
                x, present = layer(x, past_key_value=past_key_value, use_cache=True,
                                   cache_position=cache_position, static_cache=static_cache)
                presents.append(present)
            else:
                x = layer(x)

        # Final normalization
        x = self.final_norm(x)

        # Language modeling head
        logits = self.lm_head(x)

        if use_cache:
            return logits, presents

        return logits


    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=10):

        self.eval()

        for _ in range(max_new_tokens):

            # Keep context within model's maximum sequence length
            context = input_ids[:, -self.max_seq_len:]

            # Recompute the entire context
            logits = self(context)

            # Get logits of the last token
            next_token_logits = logits[:, -1, :]

            # Greedy decoding
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # Append predicted token
            input_ids = torch.cat([input_ids, next_token], dim=1)


        return input_ids

    @torch.no_grad()
    def generate_cached(self, input_ids, max_new_tokens=10):
        self.eval()

        # PREFILL: Process the complete prompt once
        logits, past_key_values = self(input_ids, use_cache=True)

        for step in range(max_new_tokens):

            # Predict next token
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            # No need to calculate logits after the final token
            if step < max_new_tokens - 1:
                logits, past_key_values = self(next_token,past_key_values=past_key_values, use_cache=True)

        return input_ids



    @torch.no_grad()
    def generate_static(self, input_ids, max_new_tokens=10):

        self.eval()

        batch_size, prompt_len = input_ids.shape
        max_cache_len = prompt_len + max_new_tokens

        if max_cache_len > self.max_seq_len:
            raise ValueError(
                "Prompt + generated tokens exceed max_seq_len"
            )

        # Allocate fixed-size K/V buffers
        static_cache = self.allocate_static_cache(batch_size=batch_size, max_cache_len=max_cache_len)

        # PREFILL
        logits, static_cache = self(input_ids, past_key_values=static_cache, use_cache=True,
                                    cache_position=0, static_cache=True)

        current_position = prompt_len

        # AUTOREGRESSIVE DECODING
        for step in range(max_new_tokens):

            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            # No need to process the final generated token
            if step < max_new_tokens - 1:

                logits, static_cache = self(next_token, past_key_values=static_cache, use_cache=True,
                                            cache_position=current_position, static_cache=True)

                current_position += 1

        return input_ids
