
import torch
import triton
import triton.language as tl


@triton.jit
def depthwise_horizontal_v2_kernel(X, W, Y, C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
                                   BLOCK_SIZE: tl.constexpr, OUTS_PER_THREAD: tl.constexpr):
    
    pid = tl.program_id(0)
    batch = tl.program_id(1)

    lane = tl.arange(0, BLOCK_SIZE)

    # Each lane handles OUTS_PER_THREAD consecutive outputs
    base = pid * BLOCK_SIZE * OUTS_PER_THREAD
    idx = base + lane * OUTS_PER_THREAD

    total = C * H * WIDTH
    mask = idx < total

    w = idx % WIDTH
    h = (idx // WIDTH) % H
    c = idx // (H * WIDTH)

    acc0 = tl.full((BLOCK_SIZE,), 0.0, tl.float32)
    acc1 = tl.full((BLOCK_SIZE,), 0.0, tl.float32)
    acc2 = tl.full((BLOCK_SIZE,), 0.0, tl.float32)
    acc3 = tl.full((BLOCK_SIZE,), 0.0, tl.float32)

    for kh in range(3):
        ih = h + kh - 1
        valid_h = (ih >= 0) & (ih < H)

        # Load a horizontal input segment once.
        # Four outputs require six input positions.
        for j in range(6):
            iw = w + j - 1

            valid = (
                mask
                & valid_h
                & (iw >= 0)
                & (iw < WIDTH)
            )

            offset = (
                batch * C * H * WIDTH
                + c * H * WIDTH
                + ih * WIDTH
                + iw
            )

            value = tl.load(X + offset, mask=valid, other=0.0)

            if j < 3:
                weight = tl.load(W + c * 9 + kh * 3 + j)
                acc0 += value * weight

            if j >= 1 and j < 4:
                weight = tl.load(W + c * 9 + kh * 3 + j - 1)
                acc1 += value * weight

            if j >= 2 and j < 5:
                weight = tl.load(W + c * 9 + kh * 3 + j - 2)
                acc2 += value * weight

            if j >= 3:
                weight = tl.load(W + c * 9 + kh * 3 + j - 3)
                acc3 += value * weight

    base_out = batch * C * H * WIDTH + idx

    tl.store(Y + base_out, acc0, mask=mask)
    tl.store(Y + base_out + 1, acc1, mask=mask & (idx + 1 < total))
    tl.store(Y + base_out + 2, acc2, mask=mask & (idx + 2 < total))
    tl.store(Y + base_out + 3, acc3, mask=mask & (idx + 3 < total))


def triton_depthwise_horizontal_v2(x, weight, BLOCK_SIZE=128, OUTS_PER_THREAD=4, num_warps=4):

    N, C, H, WIDTH = x.shape

    assert OUTS_PER_THREAD == 4

    y = torch.empty_like(x)

    grid = (triton.cdiv(C * H * WIDTH, BLOCK_SIZE * OUTS_PER_THREAD), N)

    depthwise_horizontal_v2_kernel[grid](x, weight, y, C, H, WIDTH, BLOCK_SIZE,
                                         OUTS_PER_THREAD, num_warps=num_warps)

    return y
