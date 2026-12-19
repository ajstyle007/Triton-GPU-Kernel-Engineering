# RoPE injects positional information by rotating the Query and Key vectors according to their positions.
# Where does RoPE operate?
# Q=XW_Q, K=XW_K, V=XW_V

# Q'=RoPE(Q)  K'=RoPE(K) and  V remains unchanged.


import torch
import torch.nn as nn

class RoPE(nn.Module):

    def __init__(self, head_dim, max_seq_len=128, theta=10000.0):

        super().__init__()

        assert head_dim % 2 == 0

        self.head_dim = head_dim

        # Frequency calculation
        inv_freq = 1.0 / (
            theta ** (
                torch.arange(0, head_dim, 2).float() / head_dim
            )
        )

        positions = torch.arange(max_seq_len).float()

        # Position-frequency combinations
        freqs = torch.outer(positions, inv_freq)

        # Duplicate frequencies for paired dimensions
        emb = torch.cat([freqs, freqs], dim=-1)

        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, x):

        # x: [batch, heads, seq_len, head_dim]

        seq_len = x.shape[-2]

        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]

        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        # Rotate half
        x1 = x[..., :self.head_dim // 2]
        x2 = x[..., self.head_dim // 2:]

        rotated = torch.cat([-x2, x1], dim=-1)

        return x * cos + rotated * sin

