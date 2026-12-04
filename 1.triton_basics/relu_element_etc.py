import torch
import triton
import triton.language as tl
import numpy as np

assert torch.cuda.is_available()

device = "cuda"

mat = [
        [-5,  2, -3,  7],
        [ 4, -1,  8, -6]
    ]

# ReLU in Triton
x = torch.tensor(mat, device=device, dtype=torch.float32)
print(x)


@triton.jit
def relu_kernel(x_ptr, output_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):

    # 1. Current program ka row aur column I
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)

    # 2. Current program ke rows aur columns
    rows = pid_row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # 3. 2D memory offsets
    offsets = rows[:, None] * n_cols + cols[None, :]

    # 4. Valid elements
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)

    # 5. GPU memory se data load
    x = tl.load(x_ptr + offsets, mask=mask)

    # 6. Computation
    output = tl.maximum(x, 0)

    # 7. Result GPU memory mein store
    tl.store(output_ptr + offsets, output, mask=mask)


def relu(x: torch.Tensor):

    output = torch.empty_like(x)

    n_rows, n_cols = x.shape

    BLOCK_SIZE = 2

    grid = (triton.cdiv(n_rows, BLOCK_SIZE), triton.cdiv(n_cols, BLOCK_SIZE))

    relu_kernel[grid](x, output, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)

    return output


if __name__ == "__main__":

    assert torch.cuda.is_available()

    x = torch.tensor(mat, device="cuda", dtype=torch.float32)

    output_triton = relu(x)

    output_pytorch = torch.relu(x)

    print("Input:")
    print(x)

    print("\nTriton Output:")
    print(output_triton)

    print("\nPyTorch Output:")
    print(output_pytorch)

    max_diff = torch.max(torch.abs(output_triton - output_pytorch))

    print(f"\nMax difference: {max_diff.item()}")

    if max_diff < 1e-5:
        print("Success! 2D Triton kernel ran correctly.")
    else:
        print("Results differ.")


# tensor([[-5.,  2., -3.,  7.],
#         [ 4., -1.,  8., -6.]], device='cuda:0')
# Input:
# tensor([[-5.,  2., -3.,  7.],
#         [ 4., -1.,  8., -6.]], device='cuda:0')

# Triton Output:
# tensor([[0., 2., 0., 7.],
#         [4., 0., 8., 0.]], device='cuda:0')

# PyTorch Output:
# tensor([[0., 2., 0., 7.],
#         [4., 0., 8., 0.]], device='cuda:0')

# Max difference: 0.0
# Success! 2D Triton kernel ran correctly.