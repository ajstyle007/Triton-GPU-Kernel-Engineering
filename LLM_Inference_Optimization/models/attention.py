import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rope import RoPE

class CausalSelfAttention(nn.Module):

    def __init__(self, hidden_dim=128, num_heads=4, max_seq_len=128):

        super().__init__()

        assert hidden_dim % num_heads == 0

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Q, K, V projections
        self.qkv_proj = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)

        # Output projection
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Rotary positional embedding
        self.rope = RoPE(self.head_dim, max_seq_len)


    def forward(self, x):

        B, S, D = x.shape

        # Combined QKV projection
        qkv = self.qkv_proj(x)

        # Split Q, K, V
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape into multiple heads
        q = q.view(B, S, self.num_heads, self.head_dim)
        k = k.view(B, S, self.num_heads, self.head_dim)
        v = v.view(B, S, self.num_heads, self.head_dim)

        # [B, H, S, D_head]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Apply RoPE to Q and K
        q = self.rope(q)
        k = self.rope(k)

        # Scaled dot-product causal attention
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # Merge heads
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, S, D)

        # Output projection
        out = self.out_proj(out)

        return out