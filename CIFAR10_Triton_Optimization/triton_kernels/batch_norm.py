import torch
import triton
import triton.language as tl

@triton.jit
def batch_norm_kernel(X, MEAN, INVSTD, WEIGHT, BIAS, Y,
                      N_ELEMENTS: tl.constexpr, CHANNELS: tl.constexpr, HW: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_ELEMENTS

    # NCHW layout: identify channel for each element
    channel = (offsets // HW) % CHANNELS

    x = tl.load(X + offsets, mask=mask, other=0)

    mean = tl.load(MEAN + channel, mask=mask, other=0)
    invstd = tl.load(INVSTD + channel, mask=mask, other=0)
    weight = tl.load(WEIGHT + channel, mask=mask, other=0)
    bias = tl.load(BIAS + channel, mask=mask, other=0)

    y = ((x - mean) * invstd) * weight + bias

    tl.store(Y + offsets, y, mask=mask)


def triton_batch_norm(x, bn, mean=None, invstd=None, weight=None, bias=None):

    assert x.is_cuda
    assert x.is_contiguous()
    assert not bn.training

    N, C, H, W = x.shape

    if mean is None:
        mean = bn.running_mean.detach()

    if invstd is None:
        invstd = torch.rsqrt(bn.running_var.detach() + bn.eps)

    if weight is None:
        weight = bn.weight.detach()

    if bias is None:
        bias = bn.bias.detach()

    output = torch.empty_like(x)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(x.numel(), BLOCK_SIZE),)

    batch_norm_kernel[grid](
        x, mean, invstd, weight, bias, output,
        x.numel(), C, H * W, BLOCK_SIZE
    )

    return output
