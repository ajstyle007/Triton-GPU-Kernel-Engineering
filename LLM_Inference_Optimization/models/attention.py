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


    def forward(self, x, past_key_value=None, use_cache=False, cache_position=None, static_cache=False):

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

        # Determine absolute token position
        if static_cache:
            assert past_key_value is not None
            assert cache_position is not None

            past_len = cache_position

        else:
            # Current token's absolute position
            past_len = 0 if past_key_value is None else past_key_value[0].shape[2]

        # Apply RoPE to Q and K
        q = self.rope(q, position_offset=past_len)
        k = self.rope(k, position_offset=past_len)

        if static_cache:
            # Reuse preallocated K/V buffers
            k_cache, v_cache = past_key_value

            end_position = cache_position + S

            k_cache[:, :, cache_position:end_position, :].copy_(k)
            v_cache[:, :, cache_position:end_position, :].copy_(v)

            # Attend only to valid cached positions
            k = k_cache[:, :, :end_position, :]
            v = v_cache[:, :, :end_position, :]

            is_causal = (cache_position == 0)

        else:
            # Append new K/V to previous cache
            if past_key_value is not None:
                past_k, past_v = past_key_value
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)

            # Prefill: causal attention
            # Decode: all cached keys are already from past/current positions
            is_causal = past_key_value is None

        # Scaled dot-product causal attention
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        # Merge heads
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, S, D)

        # Output projection
        out = self.out_proj(out)

        if use_cache:
            if static_cache:
                return out, past_key_value
            return out, (k, v)

        return out