# Phase 3 — LayerNorm
# Step 1 — What is LayerNorm?
# full name Layer Normalization

# the main purpose of this is to normalize the input values, so that there distribution will be controlled.
# in transformers arch LayerNorm used for training and model stability

# input
x = [2.0, 4.0, 6.0, 8.0]

# of this row LayerNorm will
# calculate the mean 
# calculate the variance
# normalize the values

# Mathematical formula
#                 N
# mu = (1 / N) * sum_x_i
#                 i=1

#                 N
# sigma^2 = (1 / N) * sum_(x_i - mu)^2
#                 i=1


# hat{x}_i = x_i-mu / sqrt(sigma^2+epsilon)

# \(\mu\) = Mean
# \(\sigma^2\) = Variance
# \(\epsilon\) = Small value to avoid division by zero.

# in layerNorm there are two additional learnable params

# y_i = hat{x}_i . gamma_i + beta_i
# Gamma (\(\gamma\)): Scaling
# Beta (\(\beta\)): Shifting

import torch

A = torch.tensor([[2.0, 4.0, 6.0, 8.0]], device="cuda")

# Step 1: Mean
mean = torch.mean(A, dim=1, keepdim=True)

# Step 2: Variance
variance = torch.var(A, dim=1, keepdim=True, unbiased=False)

# Step 3: Normalize
eps = 1e-5

normalized = (A - mean) / torch.sqrt(variance + eps)

print("Input:", A)
print("Mean:", mean)
print("Variance:", variance)
print("Normalized:", normalized)

# PyTorch reference
reference = torch.nn.functional.layer_norm(A, normalized_shape=(4,), eps=eps, weight=None, bias=None)

print("PyTorch LayerNorm:", reference)
print("Correct:", torch.allclose(normalized, reference))

# Step 2 — Understand the calculation
# Input:
# [2,4,6,8]

# 1. Mean
# mu = {2+4+6+8}/{4}=5

# 2. Variance
# Mean se har value ka squared difference: [9,1,1,9]
# sigma^2 = {9+1+1+9}/{4}=5

# 3. Normalization
# # hat{x}= {x-5} / {sqrt{5+10^{-5}}

# Output:
# [-1.3416, -0.4472, 0.4472, 1.3416]

gamma = torch.tensor([1.0, 2.0, 1.0, 0.5], device="cuda")
beta = torch.tensor([0.0, 1.0, 0.0, 2.0], device="cuda")

output = normalized * gamma + beta

reference = torch.nn.functional.layer_norm(A, normalized_shape=(4,), weight=gamma, bias=beta, eps=eps)

print("Gamma:", gamma)
print("Beta:", beta)
print("Final output:", output)
print("PyTorch output:", reference)
print("Correct:", torch.allclose(output, reference))


# Step 4 — Now let's implement LayerNorm in Triton

# One important difference from Softmax:
# LayerNorm needs:
# - tl.sum() for mean.
# - tl.sum() again for variance.
# - tl.rsqrt() for reciprocal square root.
# - Element-wise multiplication with gamma.
# - Element-wise addition with beta.

# We'll implement all these operations in one kernel.


import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(input_ptr, output_ptr, gamma_ptr, beta_ptr, N: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * N + cols

    mask = cols < N

    x = tl.load(input_ptr + offsets, mask=mask, other=0.0)

    # Calculate mean
    mean = tl.sum(x, axis=0) / N

    # Calculate variance
    diff = x - mean
    variance = tl.sum(diff * diff, axis=0) / N

    # Normalize
    x_norm = diff * tl.rsqrt(variance + EPS)

    # Apply gamma and beta
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + cols, mask=mask, other=0.0)

    result = x_norm * gamma + beta

    tl.store(output_ptr + offsets, result, mask=mask)


def main():
    M, N = 4096, 1024
    EPS = 1e-5

    A = torch.randn((M, N), device="cuda", dtype=torch.float32)

    # gamma = torch.ones(N, device="cuda")
    # beta = torch.zeros(N, device="cuda")
    gamma = torch.randn(N, device="cuda")
    beta = torch.randn(N, device="cuda")

    output = torch.empty_like(A)

    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)

    # Triton LayerNorm
    layer_norm_kernel[grid](A, output, gamma, beta, N, EPS, BLOCK_SIZE)

    # PyTorch reference
    reference = torch.nn.functional.layer_norm(A, normalized_shape=(N,), weight=gamma, bias=beta, eps=EPS)

    correct = torch.allclose(output, reference, rtol=1e-4, atol=1e-4)

    print("Matrix shape:", A.shape)
    print("BLOCK_SIZE:", BLOCK_SIZE)
    print("Triton output:", output[0, :5])
    print("PyTorch output:", reference[0, :5])
    print("Correct:", correct)

    print("Output mean:", output[0].mean())
    print("Output variance:", output[0].var(unbiased=False))


    # Warmup
    for _ in range(10):
        layer_norm_kernel[grid](A, output, gamma, beta, N, EPS, BLOCK_SIZE)

    # Triton benchmark
    triton_latency = triton.testing.do_bench(
        lambda: layer_norm_kernel[grid](A, output, gamma, beta, N, EPS, BLOCK_SIZE)
    )

    # PyTorch benchmark
    pytorch_latency = triton.testing.do_bench(
        lambda: torch.nn.functional.layer_norm(A, normalized_shape=(N,), weight=gamma, bias=beta, eps=EPS)
    )

    print("\n--- LayerNorm Benchmark ---")
    print(f"Triton:  {triton_latency:.5f} ms")
    print(f"PyTorch: {pytorch_latency:.5f} ms")
    print(f"Speedup: {pytorch_latency / triton_latency:.2f}x")


if __name__ == "__main__":
    main()


#output

# Input: tensor([[2., 4., 6., 8.]], device='cuda:0')
# Mean: tensor([[5.]], device='cuda:0')
# Variance: tensor([[5.]], device='cuda:0')
# Normalized: tensor([[-1.3416, -0.4472,  0.4472,  1.3416]], device='cuda:0')
# PyTorch LayerNorm: tensor([[-1.3416, -0.4472,  0.4472,  1.3416]], device='cuda:0')
# Correct: True
# Gamma: tensor([1.0000, 2.0000, 1.0000, 0.5000], device='cuda:0')
# Beta: tensor([0., 1., 0., 2.], device='cuda:0')
# Final output: tensor([[-1.3416,  0.1056,  0.4472,  2.6708]], device='cuda:0')
# PyTorch output: tensor([[-1.3416,  0.1056,  0.4472,  2.6708]], device='cuda:0')
# Correct: True
# Matrix shape: torch.Size([4096, 1024])
# BLOCK_SIZE: 1024
# Triton output: tensor([ 0.7029, -0.9026, -0.1672,  0.6443, -1.2031], device='cuda:0')
# PyTorch output: tensor([ 0.7029, -0.9026, -0.1672,  0.6443, -1.2031], device='cuda:0')
# Correct: True
# Output mean: tensor(0.0163, device='cuda:0')
# Output variance: tensor(1.9074, device='cuda:0')

# --- LayerNorm Benchmark ---
# Triton:  0.32305 ms
# PyTorch: 0.40282 ms
# Speedup: 1.25x