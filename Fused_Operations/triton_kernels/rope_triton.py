import torch
import triton
import triton.language as tl

# ============================================================
# ROTARY POSITIONAL EMBEDDING (RoPE)
# ============================================================
#
# Input shape:
# X = [B, H, S, D]
#
# B = Batch size
# H = Number of attention heads
# S = Sequence length
# D = Head dimension
#
# Interleaved pairing:
# (x0, x1), (x2, x3), (x4, x5) ...
#
# Rotation:
# x0' = x0*cos(angle) - x1*sin(angle)
# x1' = x0*sin(angle) + x1*cos(angle)
# ============================================================


@triton.jit
def rope_kernel(X, Y, TOTAL_ELEMENTS: tl.constexpr, SEQ_LEN: tl.constexpr, 
                HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    # Each program processes a chunk of flattened
    # batch, head, sequence and dimension data.
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Total number of elements
    total_elements = TOTAL_ELEMENTS

    # Ignore offsets outside the tensor
    mask = offsets < total_elements

    # --------------------------------------------------------
    # 1. Recover dimension index
    # --------------------------------------------------------

    # Dimension index within a head
    dim_idx = offsets % HEAD_DIM

    # Each even dimension is paired with the next odd dimension.
    # For example: 0 pairs with 1, 2 pairs with 3.
    pair_idx = dim_idx // 2

    # --------------------------------------------------------
    # 2. Recover sequence position
    # --------------------------------------------------------

    # Elements belonging to one sequence position
    seq_idx = (offsets // HEAD_DIM) % SEQ_LEN

    # --------------------------------------------------------
    # 3. Calculate RoPE frequency
    # --------------------------------------------------------

    # theta_i = 1 / (10000 ** (2*i / D))
    inv_freq = tl.exp(-2.0 * pair_idx * tl.log(10000.0) / HEAD_DIM)

    # Rotation angle = position * frequency
    angle = seq_idx * inv_freq

    cos_val = tl.cos(angle)
    sin_val = tl.sin(angle)

    # --------------------------------------------------------
    # 4. Load current value and its paired value
    # --------------------------------------------------------

    # Even dimension pairs with odd dimension and vice versa.
    pair_offsets = offsets ^ 1

    x1 = tl.load(X + offsets, mask=mask, other=0.0)
    x2 = tl.load(X + pair_offsets, mask=mask, other=0.0)

    # --------------------------------------------------------
    # 5. Apply rotation
    # --------------------------------------------------------

    # Even dimensions:
    # x0*cos - x1*sin
    even_result = x1 * cos_val - x2 * sin_val

    # Odd dimensions:
    # x1*cos + x0*sin
    odd_result = x2 * sin_val + x1 * cos_val

    # Select correct output according to dimension parity
    result = tl.where(
        dim_idx % 2 == 0,
        even_result,
        odd_result,
    )

    # --------------------------------------------------------
    # 6. Store result
    # --------------------------------------------------------

    tl.store(Y + offsets, result, mask=mask)


# ============================================================
# PYTHON WRAPPER
# ============================================================

def apply_rope(x):

    """
    x: [B, H, S, D]

    Returns:
        RoPE-applied tensor with same shape.
    """

    B, H, S, D = x.shape

    # RoPE pairs dimensions, so D must be even.
    assert D % 2 == 0

    assert x.is_cuda
    assert x.dtype == torch.float32
    assert x.is_contiguous()

    # Allocate output tensor
    output = torch.empty_like(x)

    # Number of elements processed by one program
    BLOCK_SIZE = 256

    # Total elements across the complete tensor
    total_elements = B * H * S * D

    # Calculate number of Triton programs
    grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

    # Launch kernel
    rope_kernel[grid](x, output, total_elements, S, D, BLOCK_SIZE)

    return output
