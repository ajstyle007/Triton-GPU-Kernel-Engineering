import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_horizontal_kernel(X, W, Y, C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr, 
                                BLOCK_SIZE: tl.constexpr):

    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = C * H * WIDTH
    batch = tl.program_id(1)

    mask = idx < total

    w = idx % WIDTH
    h = (idx // WIDTH) % H
    c = idx // (H * WIDTH)

    acc = tl.full((BLOCK_SIZE,), 0.0, dtype=tl.float32)

    for kh in range(3):
        ih = h + kh - 1
        valid_h = (ih >= 0) & (ih < H)

        for kw in range(3):
            iw = w + kw - 1
            valid = mask & valid_h & (iw >= 0) & (iw < WIDTH)

            x_offset = batch * C * H * WIDTH + c * H * WIDTH + ih * WIDTH + iw

            x = tl.load(X + x_offset, mask=valid, other=0.0)
            weight = tl.load(W + c * 9 + kh * 3 + kw)

            acc += x * weight

    y_offset = batch * C * H * WIDTH + idx
    tl.store(Y + y_offset, acc, mask=mask)


def triton_depthwise_horizontal(x, weight, BLOCK_SIZE=128, num_warps=4):
    N, C, H, WIDTH = x.shape
    y = torch.empty_like(x)

    grid = (triton.cdiv(C * H * WIDTH, BLOCK_SIZE), N)

    depthwise_horizontal_kernel[grid](x, weight, y, C, H, WIDTH, BLOCK_SIZE, num_warps=num_warps)

    return y
