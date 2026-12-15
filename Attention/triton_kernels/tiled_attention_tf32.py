# Step 1 — Understand the tile structure
# Our input:
# - Q: (128, 64)
# - K: (128, 64)
# - V: (128, 64)

# Each program loads:
# - 16 query vectors.
# - 32 key vectors.
# - 32 value vectors.

# One program's computation
# Q tile
# 16 × 64

# K tile
# 32 × 64

# Attention scores
# 16 × 32
# Q tile × K tile transpose

# V tile: 32 × 64

# Weighted sum produces a partial output of shape 16 × 64.

#code
import torch
import triton
import triton.language as tl
import math

@triton.jit
def tiled_attention_tf32_kernel(Q, K, V, O, N: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):

    # Identify the query tile handled by this program
    pid_m = tl.program_id(0)

    # Generate query and head-dimension offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    # Head dimensions
    offs_d = tl.arange(0, BLOCK_D)

    # Load Q tile
    q = tl.load(Q + offs_m[:, None] * D + offs_d[None, :], mask=(offs_m[:, None] < N) & (offs_d[None, :] < D),
                other=0.0)

    

    # from here we will implement the online softmax

    # m_i: running maximum
    # l_i: running sum
    # acc: running weighted sum of V

    # Initialize online softmax statistics
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)


    # Iterate over K/V tiles
    for start_n in range(0, N, BLOCK_N):

        # Key positions
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
                K + offs_n[None, :] * D + offs_d[:, None], mask=(offs_n[None, :] < N) & (offs_d[:, None] < D),
                other=0.0)

        v = tl.load(
            V + offs_n[:, None] * D + offs_d[None, :],
            mask=(offs_n[:, None] < N) & (offs_d[None, :] < D),
            other=0.0
        )

        # Compute scaled attention scores
        scores = tl.dot(q, k, input_precision="ieee")
        # scores = tl.dot(q, k, input_precision="tf32x3")
        scores = scores * SCALE

        # Apply causal mask and sequence boundary mask
        causal_mask = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] < N)
            & (offs_m[:, None] < N)
        )

        scores = tl.where(causal_mask, scores, float("-inf"))

        m_ij = tl.max(scores, axis=1)

        # Handle rows with no valid keys in this tile
        m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)

        # Update running maximum
        m_new = tl.maximum(m_i, m_ij)

        # Rescale previous and current contributions
        alpha = tl.exp(m_i - m_new)
        beta = tl.where(m_ij == float("-inf"), 0.0, tl.exp(m_ij - m_new))

        # Compute probabilities relative to current tile maximum
        p = tl.exp(scores - m_ij_safe[:, None])
        p = tl.where(causal_mask, p, 0.0)


        # Current tile exponential sum
        l_ij = tl.sum(p, axis=1)

        # Update running softmax denominator
        l_i = alpha * l_i + beta * l_ij

        # Compute weighted value contribution
        pv = tl.dot(p, v, input_precision="ieee")
        # pv = tl.dot(p, v, input_precision="tf32x3")

        # alpha[:, None] → (16, 1)
        # beta[:, None] → (16, 1)
        # acc, pv → (16, 64)

        # Update running weighted sum
        acc = alpha[:, None] * acc + beta[:, None] * pv

        # Update running maximum
        m_i = m_new


    # Normalize final attention output
    output = acc / l_i[:, None]

    # Store output tile
    tl.store(
        O + offs_m[:, None] * D + offs_d[None, :],
        output,
        mask=(offs_m[:, None] < N) & (offs_d[None, :] < D)
    )


def tiled_attention_tf32(q, k, v, BLOCK_M=32, BLOCK_N=64, BLOCK_D=64, num_stages=1):

    B, H, N, D = q.shape

    assert B == 1 and H == 1
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.dtype == torch.float32
    assert k.dtype == torch.float32
    assert v.dtype == torch.float32
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert D == BLOCK_D

    output = torch.empty_like(q)

    scale = D ** -0.5

    grid = (triton.cdiv(N, BLOCK_M),)

    tiled_attention_tf32_kernel[grid](q, k, v, output, N, D, scale, BLOCK_M, BLOCK_N, BLOCK_D, num_warps=4,
                                      num_stages=num_stages)

    return output
    


# Best config
# BLOCK_M = 32
# BLOCK_N = 64
# BLOCK_D = 64
# num_warps = 4
# input_precision = "ieee"