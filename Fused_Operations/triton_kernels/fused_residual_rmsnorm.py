# Y = RMSNorm(X + Residual)
# We'll fuse residual addition and RMSNorm into a single Triton kernel, 
# avoiding an intermediate global-memory write/read.

import torch
import triton
import triton.language as tl

@triton.jit
def fused_residual_rmsnorm_kernel(X, Residual, Gamma, Y, N: tl.constexpr, 
                                  EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)

    mask = cols < N

    # Load input and residual
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)

    residual = tl.load(Residual + row * N + cols, mask=mask, other=0.0)

    # Fused residual addition
    z = x + residual

    # RMSNorm
    square = z * z
    mean_square = tl.sum(square, axis=0) / N
    rms = tl.rsqrt(mean_square + EPS)

    gamma = tl.load(Gamma + cols, mask=mask, other=0.0)
    output = z * rms * gamma

    tl.store(Y + row * N + cols, output, mask=mask)


def fused_residual_rmsnorm(x, residual, gamma, eps=1e-5):

    assert x.shape == residual.shape
    assert x.ndim == 2
    assert x.is_cuda and residual.is_cuda and gamma.is_cuda
    assert x.dtype == torch.float32
    assert residual.dtype == torch.float32
    assert gamma.dtype == torch.float32
    assert x.is_contiguous()
    assert residual.is_contiguous()
    assert gamma.is_contiguous()
    assert gamma.numel() == x.shape[1]

    batch, hidden_size = x.shape

    block_size = triton.next_power_of_2(hidden_size)

    output = torch.empty_like(x)

    fused_residual_rmsnorm_kernel[(batch,)](x, residual, gamma, output, hidden_size, 
                                            eps, block_size, num_warps=4)

    return output


# Understand what we fused
# Without fusion
# X + Residual
#      ↓
# Intermediate Tensor
#      ↓
#    RMSNorm
#      ↓
#    Output

# With fusion
# X + Residual
#      ↓
#    RMSNorm
#      ↓
#    Output