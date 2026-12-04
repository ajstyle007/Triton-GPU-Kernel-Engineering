# RMSNorm (Root Mean Square Normalization)

# Step 1 — What is RMSNorm?
# RMSNorm is a normalization operation similar to LayerNorm, but with one important difference:

# LayerNorm: Calculates the mean, subtracts the mean, and calculates the variance.
# RMSNorm: Does not subtract the mean. It directly calculates the Root Mean Square.

# Mathematical formula
#                        N
# RMS(x)=sqrt{{1}/{N} * sum_x_i^2+epsilon}
#                        i=1

# y_i= ({x_i} / {RMS(x)} ). gamma_i

# here:
# - \(N\) = Number of features
# - \(\epsilon\) = Numerical stability
# - \(\gamma\) = Learnable scaling parameter

# note: in basic RMSNorm beta is not parameter


# Step 2 — PyTorch experiment

import torch

A = torch.tensor([[2.0, 4.0, 6.0, 8.0]], device="cuda")

eps = 1e-5

# Step 1: Square
squared = A * A

# Step 2: Mean of squares
mean_square = torch.mean(squared, dim=1, keepdim=True)

# Step 3: Root Mean Square
rms = torch.sqrt(mean_square + eps)

# Step 4: Normalize
normalized = A / rms

gamma = torch.tensor([[1.0, 2.0, 0.5, 1.5]], device="cuda")

output = normalized * gamma

print("Input:", A)
print("Mean Square:", mean_square)
print("RMS:", rms)
print("Normalized:", normalized)
print("Gamma:", gamma)
print("Final RMSNorm Output:", output)


# RMSNorm in Triton
# Concept: Each GPU program will process one row:

# Loads the row.
# Calculates the mean of the squares.
# Calculates the RMS
# Normalizes and multiplies by gamma.
# Stores the final output.

import triton
import triton.language as tl
import triton.testing


@triton.jit
def rms_norm_kernel(input_ptr, output_ptr, gamma_ptr, N: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * N + cols

    mask = cols < N

    x = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0)

    squared = x * x
    mean_square = tl.sum(squared, axis=0) / N

    rms = tl.sqrt(mean_square + EPS)

    normalized = x / rms
    result = normalized * gamma

    tl.store(output_ptr + offsets, result, mask=mask)


def main():

    # Input dimensions
    # M, N = A.shape
    M, N = 4096, 1024
    eps = 1e-5

    A = torch.randn((M, N), device="cuda", dtype=torch.float32)

    gamma = torch.randn((N,), device="cuda", dtype=torch.float32)

    # Output tensor
    triton_output = torch.empty_like(A)

    # Block size
    BLOCK_SIZE = triton.next_power_of_2(N)

    # Grid: one program per row
    grid = (M,)

    # PyTorch reference
    mean_square = torch.mean(A * A, dim=1, keepdim=True)
    rms = torch.sqrt(mean_square + eps)
    output = (A / rms) * gamma

    # Launch kernel
    rms_norm_kernel[grid](A, triton_output, gamma, N, eps, BLOCK_SIZE)

    # print("Triton Output:", triton_output)
    print("Triton Output:", output)

    # Compare with PyTorch
    print("Correct:", torch.allclose(output, triton_output, rtol=1e-4, atol=1e-4))

    print("Max Error:", torch.max(torch.abs(output - triton_output)).item())


    # Warmup
    for _ in range(10):
        rms_norm_kernel[grid](
            A, triton_output, gamma, N, eps, BLOCK_SIZE
        )

    # Triton benchmark
    triton_ms = triton.testing.do_bench(
        lambda: rms_norm_kernel[grid](
            A, triton_output, gamma, N, eps, BLOCK_SIZE
        )
    )

    # PyTorch benchmark
    pytorch_ms = triton.testing.do_bench(
        lambda: (A / torch.sqrt(
            torch.mean(A * A, dim=1, keepdim=True) + eps
        )) * gamma
    )

    print(f"Triton RMSNorm: {triton_ms:.4f} ms")
    print(f"PyTorch RMSNorm: {pytorch_ms:.4f} ms")
    print(f"Speedup: {pytorch_ms / triton_ms:.2f}x")


if __name__ == "__main__":
    main()


#output

# Input: tensor([[2., 4., 6., 8.]], device='cuda:0')
# Mean Square: tensor([[30.]], device='cuda:0')
# RMS: tensor([[5.4772]], device='cuda:0')
# Normalized: tensor([[0.3651, 0.7303, 1.0954, 1.4606]], device='cuda:0')
# Gamma: tensor([[1.0000, 2.0000, 0.5000, 1.5000]], device='cuda:0')
# Final RMSNorm Output: tensor([[0.3651, 1.4606, 0.5477, 2.1909]], device='cuda:0')
# Triton Output: tensor([[-5.4645e-02, -1.0340e+00, -4.0853e-01,  ...,  2.4035e+00,
#           1.4067e+00, -6.8352e-03],
#         [ 4.5840e-02,  9.2777e-01,  2.6351e-01,  ..., -2.4784e-02,
#           7.2468e-01,  5.5884e-03],
#         [ 6.8692e-03,  1.3123e+00,  1.5924e+00,  ...,  2.6318e+00,
#           4.6446e-01,  3.1572e-02],
#         ...,
#         [ 5.8755e-02, -3.2437e-01, -1.1369e+00,  ..., -1.1247e+00,
#          -1.4682e-01, -1.7343e-02],
#         [ 5.6960e-04, -7.6629e-01,  1.6090e-01,  ...,  1.7877e-01,
#          -5.0738e-02, -2.0430e-02],
#         [-7.5122e-02,  2.2725e-01,  1.3649e+00,  ...,  7.7347e-01,
#          -7.5071e-01,  1.7803e-02]], device='cuda:0')
# Correct: True
# Max Error: 1.9073486328125e-06
# Triton RMSNorm: 0.3226 ms
# PyTorch RMSNorm: 1.1336 ms
# Speedup: 3.51x

# Why is Triton faster?
# Triton kernel performs these operations inside one GPU kernel:
# 1. Square values.
# 2. Calculate mean of squares.
# 3. Calculate RMS.
# 4. Normalize.
# 5. Apply gamma.

# PyTorch's separate operations create intermediate tensors and launch multiple GPU operations.

# Important: This is an end-to-end comparison, not a pure kernel-only comparison. 
# PyTorch allocates intermediate tensors, whereas Triton reuses a preallocated output. 
# So 3.51x is specific to this benchmark setup, not a universal speedup.