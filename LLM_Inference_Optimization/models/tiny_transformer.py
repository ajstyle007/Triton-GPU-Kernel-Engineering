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


    def forward(self, x):

        # Attention + residual
        x = x + self.attention(self.attention_norm(x))

        # MLP + residual
        x = x + self.mlp(self.mlp_norm(x))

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

    def forward(self, input_ids):

        B, S = input_ids.shape

        assert S <= self.max_seq_len

        # Token embedding
        x = self.token_embedding(input_ids)

        # Transformer blocks
        for layer in self.layers:
            x = layer(x)

        # Final normalization
        x = self.final_norm(x)

        # Predict vocabulary logits
        logits = self.lm_head(x)

        return logits
