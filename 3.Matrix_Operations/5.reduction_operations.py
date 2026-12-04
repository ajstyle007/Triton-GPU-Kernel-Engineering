# Reduction Operations in Triton
# in this we will learn
# Sum of a row
# Sum of a column
# Maximum and minimum
# tl.sum() and tl.max()
# Parallel reduction
# this will be foundation to understand the Softmax, LayerNorm aur RMSNorm

import torch

A = torch.tensor([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12]
], device="cuda", dtype=torch.float32)

# Row-wise sum
row_sum = torch.sum(A, dim=1)

# Column-wise sum
col_sum = torch.sum(A, dim=0)

# Maximum
max_value = torch.max(A)

# Minimum
min_value = torch.min(A)

print("Matrix:")
print(A)

print("Row sum:", row_sum)
print("Column sum:", col_sum)
print("Maximum:", max_value)
print("Minimum:", min_value)

#output
# Matrix:
# tensor([[ 1.,  2.,  3.,  4.],
#         [ 5.,  6.,  7.,  8.],
#         [ 9., 10., 11., 12.]], device='cuda:0')
# Row sum: tensor([10., 26., 42.], device='cuda:0')
# Column sum: tensor([15., 18., 21., 24.], device='cuda:0')
# Maximum: tensor(12., device='cuda:0')
# Minimum: tensor(1., device='cuda:0')


import triton
import triton.language as tl

@triton.jit
def row_sum_kernel(input_ptr, output_ptr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)

    offsets = row * N + cols

    mask = cols < N

    x = tl.load(input_ptr + offsets, mask=mask, other=0)

    result = tl.sum(x, axis=0)

    tl.store(output_ptr + row, result)

@triton.jit
def col_sum_kernel(input_ptr, output_ptr, M: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_SIZE)

    offsets = rows * N + col

    mask = rows < M

    x = tl.load(input_ptr + offsets, mask=mask, other=0)

    result = tl.sum(x, axis=0)

    tl.store(output_ptr + col, result)


@triton.jit
def row_min_kernel(input_ptr, output_ptr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)

    offsets = row * N + cols

    mask = cols < N

    x = tl.load(input_ptr + offsets, mask=mask, other=0)

    result = tl.min(x, axis=0)

    tl.store(output_ptr + row, result)

@triton.jit
def row_max_kernel(input_ptr, output_ptr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)

    offsets = row * N + cols

    mask = cols < N

    x = tl.load(input_ptr + offsets, mask=mask, other=0)

    result = tl.max(x, axis=0)

    tl.store(output_ptr + row, result)



def main():

    A = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12]
    ], device="cuda", dtype=torch.float32)

    # M, N = A.shape
    M, N = 4096, 1024

    A = torch.randn((M, N), device="cuda", dtype=torch.float32)
    output = torch.empty((M,), device="cuda")
    col_output = torch.empty((N,), device="cuda", dtype=torch.float32)

    # BLOCK_SIZE = triton.next_power_of_2(M)
    # grid = (M,)
    # grid = (N,)

    # row_sum_kernel[grid](A, output, N, BLOCK_SIZE)
    # col_sum_kernel[grid](A, col_output, M, N, BLOCK_SIZE)

    # Row-wise reduction
    ROW_BLOCK_SIZE = triton.next_power_of_2(N)
    row_grid = (M,)

    row_sum_kernel[row_grid](A, output, N, ROW_BLOCK_SIZE)

    # Column-wise reduction
    COL_BLOCK_SIZE = triton.next_power_of_2(M)
    col_grid = (N,)

    col_sum_kernel[col_grid](A, col_output, M, N, COL_BLOCK_SIZE)


    print("Triton Row Sum:", output)
    print("Correct:", torch.equal(output, torch.sum(A, dim=1)))

    reference = torch.sum(A, dim=1)

    # print("Correct:", torch.allclose(output, reference))

    diff = torch.abs(output - reference)

    print("Triton first 10:", output[:10])
    print("PyTorch first 10:", reference[:10])

    print("Maximum absolute error:", diff.max().item())
    print("Mean absolute error:", diff.mean().item())

    print("Correct:", torch.allclose(output, reference, rtol=1e-4, atol=1e-4))



    # col_sum_kernel
    # PyTorch reference
    reference_col_sum = torch.sum(A, dim=0)

    print("Triton Column Sum:", col_output)
    print("PyTorch Column Sum:", reference_col_sum)

    print(
        "Correct:",
        torch.allclose(col_output, reference_col_sum, rtol=1e-4, atol=1e-4)
    )



    # Row-wise Minimum
    min_output = torch.empty((M,), device="cuda", dtype=torch.float32)

    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)

    row_min_kernel[grid](A, min_output, N, BLOCK_SIZE)

    reference_min = torch.min(A, dim=1).values

    print("\nTriton Row Minimum:", min_output)
    print("PyTorch Row Minimum:", reference_min)
    print("Min Correct:", torch.allclose(min_output, reference_min, rtol=1e-4, atol=1e-4))

    # Row-wise Maximum
    max_output = torch.empty((M,), device="cuda", dtype=torch.float32)

    row_max_kernel[grid](A, max_output, N, BLOCK_SIZE)

    reference_max = torch.max(A, dim=1).values

    print("\nTriton Row Maximum:", max_output)
    print("PyTorch Row Maximum:", reference_max)
    print("Max Correct:", torch.allclose(max_output, reference_max, rtol=1e-4, atol=1e-4))

if __name__ == "__main__":
    main()



# Matrix:
# tensor([[ 1.,  2.,  3.,  4.],
#         [ 5.,  6.,  7.,  8.],
#         [ 9., 10., 11., 12.]], device='cuda:0')
# Row sum: tensor([10., 26., 42.], device='cuda:0')
# Column sum: tensor([15., 18., 21., 24.], device='cuda:0')
# Maximum: tensor(12., device='cuda:0')
# Minimum: tensor(1., device='cuda:0')
# Triton Row Sum: tensor([ -4.5301,  14.8633,  55.3799,  ...,  -1.0063,  -0.8112, -22.2018],
#        device='cuda:0')
# Correct: False
# Triton first 10: tensor([ -4.5301,  14.8633,  55.3799, -24.9225, -25.9560,  24.8155,   4.2096,
#         -63.1356, -67.9279, -22.6363], device='cuda:0')
# PyTorch first 10: tensor([ -4.5301,  14.8633,  55.3799, -24.9225, -25.9560,  24.8155,   4.2096,
#         -63.1356, -67.9279, -22.6363], device='cuda:0')
# Maximum absolute error: 1.52587890625e-05
# Mean absolute error: 3.023887984454632e-06
# Correct: True
# Triton Column Sum: tensor([-21.4851, -19.4381,   3.2029,  ...,  45.8693,  80.1569,  12.5709],
#        device='cuda:0')
# PyTorch Column Sum: tensor([-21.4851, -19.4381,   3.2029,  ...,  45.8693,  80.1569,  12.5709],
#        device='cuda:0')
# Correct: True