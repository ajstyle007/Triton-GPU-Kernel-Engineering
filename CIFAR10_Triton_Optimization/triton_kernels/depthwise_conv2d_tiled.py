import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_conv2d_tiled_kernel(X, W, Y, C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
                                  H_OUT: tl.constexpr, W_OUT: tl.constexpr, PADDING: tl.constexpr, 
                                  BLOCK_SIZE: tl.constexpr):

    # One program processes a tile of one output row
    tile_id = tl.program_id(0)
    row_id = tl.program_id(1)

    oh = row_id % H_OUT
    c = (row_id // H_OUT) % C
    n = row_id // (C * H_OUT)

    out_cols = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Input tile needs BLOCK_SIZE + 2 values for a 3x3 filter
    input_offsets = tl.arange(0, 256)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Input row's starting column
    input_col_start = tile_id * BLOCK_SIZE - PADDING

    # Process three filter rows
    for kh in tl.static_range(3):

        ih = oh + kh - PADDING

        # Load one contiguous input segment
        input_cols = input_col_start + input_offsets

        x_offsets = (n * C * H * WIDTH + c * H * WIDTH + ih * WIDTH + input_cols)

        valid_input = ((input_offsets < BLOCK_SIZE + 2) & (ih >= 0) & (ih < H) & (input_cols >= 0) & (input_cols < WIDTH))

        row_data = tl.load(X + x_offsets, mask=valid_input, other=0.0)

        # Reuse the loaded row for all 3 filter columns
        for kw in tl.static_range(3):

            indices = tl.arange(0, BLOCK_SIZE) + kw
            shifted = tl.gather(row_data, indices, axis=0)

            weight = tl.load(W + c * 9 + kh * 3 + kw)

            acc += shifted * weight


    output_offsets = (n * C * H_OUT * W_OUT + c * H_OUT * W_OUT + oh * W_OUT + out_cols)

    output_mask = out_cols < W_OUT

    tl.store(Y + output_offsets, acc, mask=output_mask)


def triton_depthwise_conv2d_tiled(x, weight, padding=1, BLOCK_SIZE=128):

    assert x.is_cuda and weight.is_cuda
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.dtype == torch.float32
    assert weight.dtype == torch.float32
    assert weight.shape[1:] == (1, 3, 3)


    N, C, H, WIDTH = x.shape
    H_OUT = H
    W_OUT = WIDTH

    output = torch.empty((N, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

    grid = (triton.cdiv(W_OUT, BLOCK_SIZE), N * C * H_OUT)

    depthwise_conv2d_tiled_kernel[grid](x, weight, output, C, H, WIDTH, H_OUT, W_OUT,
                                        padding, BLOCK_SIZE, num_warps=4)

    return output

# Important: Ye first tiled version specifically 3×3, stride 1 aur same-size output ke liye hai. 
# Ismein tl.gather() already loaded input row ke values ko shift karke reuse karta hai.
