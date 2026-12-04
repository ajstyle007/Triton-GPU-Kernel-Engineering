import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def conv2d_fp32_tiled_kernel(X, W, Y, C_IN: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
                                C_OUT: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr, H_OUT: tl.constexpr,
                                W_OUT: tl.constexpr, STRIDE: tl.constexpr, PADDING: tl.constexpr, 
                                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):

    # Each program processes a tile of output positions
    # and output channels.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch_idx = tl.program_id(2)

    P: tl.constexpr = H_OUT * W_OUT

    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    oh = m // W_OUT
    ow = m % W_OUT

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Reduction over input channels and kernel positions
    for ci in range(C_IN):
        for kh in range(KH):
            for kw in range(KW):

                ih = oh * STRIDE - PADDING + kh
                iw = ow * STRIDE - PADDING + kw

                x_offsets = (batch_idx * C_IN * H * WIDTH + ci * H * WIDTH + ih * WIDTH + iw)

                x_mask = ((m < P) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < WIDTH))

                x = tl.load(X + x_offsets, mask=x_mask, other=0.0)

                w_offsets = n * (C_IN * KH * KW) + (ci * KH * KW + kh * KW + kw)

                w = tl.load(W + w_offsets, mask=n < C_OUT, other=0.0)

                acc += x[:, None] * w[None, :]

    y_offsets = (batch_idx * C_OUT * P + n[None, :] * P + m[:, None])

    y_mask = ((m[:, None] < P) & (n[None, :] < C_OUT))

    tl.store(Y + y_offsets, acc, mask=y_mask)


def triton_conv2d_fp32_tiled(x, weight, stride=1, padding=0, BLOCK_M=32, BLOCK_N=16, num_warps=4):

    assert x.is_cuda and weight.is_cuda
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.dtype == torch.float32
    assert weight.dtype == torch.float32

    N, C_IN, H, WIDTH = x.shape
    C_OUT, _, KH, KW = weight.shape

    H_OUT = (H + 2 * padding - KH) // stride + 1
    W_OUT = (WIDTH + 2 * padding - KW) // stride + 1

    output = torch.empty((N, C_OUT, H_OUT, W_OUT), device=x.device, dtype=torch.float32)

    grid = (triton.cdiv(H_OUT * W_OUT, BLOCK_M), triton.cdiv(C_OUT, BLOCK_N), N)

    conv2d_fp32_tiled_kernel[grid](x, weight, output, C_IN, H, WIDTH, C_OUT, KH, KW, 
                                   H_OUT, W_OUT, stride, padding, BLOCK_M, BLOCK_N, num_warps=num_warps)

    return output
