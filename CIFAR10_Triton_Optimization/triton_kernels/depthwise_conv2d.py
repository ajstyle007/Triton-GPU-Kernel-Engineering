import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_conv2d_kernel(X, W, Y, N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr, 
                            K: tl.constexpr, H_OUT: tl.constexpr, W_OUT: tl.constexpr, STRIDE: tl.constexpr,
                            PADDING: tl.constexpr, BLOCK_SIZE: tl.constexpr,):

    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total_elements = N * C * H_OUT * W_OUT

    mask = offsets < total_elements

    # Flattened output index -> N, C, H, W
    ow = offsets % W_OUT
    oh = (offsets // W_OUT) % H_OUT
    c = (offsets // (W_OUT * H_OUT)) % C
    n = offsets // (C * H_OUT * W_OUT)

    # Input coordinates
    ih_start = oh * STRIDE - PADDING
    iw_start = ow * STRIDE - PADDING

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Each channel has its own K x K filter
    for kh in range(K):
        for kw in range(K):

            ih = ih_start + kh
            iw = iw_start + kw

            x_offsets = (n * C * H * WIDTH + c * H * WIDTH + ih * WIDTH + iw)

            w_offsets = c * K * K + kh * K + kw

            valid = (mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < WIDTH))

            x = tl.load(X + x_offsets, mask=valid, other=0.0)
            w = tl.load(W + w_offsets, mask=mask, other=0.0)

            acc += x * w

    tl.store(Y + offsets, acc, mask=mask)

def triton_depthwise_conv2d(x, weight, stride=1, padding=0, BLOCK_SIZE=256, num_warps=4):

    assert x.is_cuda and weight.is_cuda
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.dtype == torch.float32
    assert weight.dtype == torch.float32

    N, C, H, WIDTH = x.shape
    C_WEIGHT, ONE, K_H, K_W = weight.shape

    assert C_WEIGHT == C
    assert ONE == 1
    assert K_H == K_W

    K = K_H

    H_OUT = (H + 2 * padding - K) // stride + 1
    W_OUT = (WIDTH + 2 * padding - K) // stride + 1

    output = torch.empty((N, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

    total_elements = N * C * H_OUT * W_OUT

    grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

    depthwise_conv2d_kernel[grid](x, weight, output, N, C, H, WIDTH, K, H_OUT, W_OUT, stride, padding, BLOCK_SIZE, num_warps=num_warps)

    return output


