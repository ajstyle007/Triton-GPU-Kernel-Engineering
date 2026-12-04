# Softmax: Understand the concept
# Softmax converts the numbers of vectors into probabilities

# Formula:
# [Softmax(x_i)= (e^{x_i}) / sum_j e^{x_j}]

# Input:
# x = torch.tensor([2.0, 1.0, 0.1])

# Softmax output approximately:
# [0.659, 0.242, 0.099]

#Notice
#every output is between 1 and 1
#all the outputs sum is equal to 1
#larger input gets higher probability

import torch

x = torch.tensor([2.0, 1.0, 0.1], device="cuda")

output = torch.softmax(x, dim=0)

print("Input:", x)
print("Softmax:", output)
print("Sum:", output.sum())

#output
# Input: tensor([2.0000, 1.0000, 0.1000], device='cuda:0')
# Softmax: tensor([0.6590, 0.2424, 0.0986], device='cuda:0')
# Sum: tensor(1., device='cuda:0')


#lets understand how softmax calculated internally
#there are three main operations in the softmax
# 1.every element exponent : e^x
# 2.all exponentails sum
# 3.divide every exponential to total sum

# input x
# 2.0  1.0  0.1

# Step 1: Exponential e^x
# 7.389  2.718  1.105

# Step 2: Sum
# (7.389+2.718+1.105=11.212)

# Step 3: Divide by sum
# 7.389/11.212 = 0.659  2.718/11.212 = 0.242  1.105/11.212 = 0.099  << probabilities

# Final probability sum ≈ 1.0


# Step 3 — Important GPU concept: Numerical Stability

# Directly calculating \(e^{x_i}\) can cause overflow when input values are very large.

# For example:
# x = torch.tensor([1000.0, 1001.0, 1002.0], device="cuda")

# Exponentials of these values are too large for FP32.

# Solution: Subtract the maximum input before calculating exponentials.

# Softmax(x_i)= (e^x_i-max(x)) / (sum_j e^x_j-max(x))
# Mathematically, the result will be same but it will improve the numerically stability


x = torch.tensor([1000.0, 1001.0, 1002.0], device="cuda")

# Direct calculation
direct = torch.exp(x) / torch.exp(x).sum()

# Numerically stable calculation
x_max = torch.max(x)
stable = torch.exp(x - x_max)
stable = stable / stable.sum()

print("Direct:", direct)
print("Stable:", stable)
print("PyTorch:", torch.softmax(x, dim=0))
#output
# Direct: tensor([nan, nan, nan], device='cuda:0')
# Stable: tensor([0.0900, 0.2447, 0.6652], device='cuda:0')
# PyTorch: tensor([0.0900, 0.2447, 0.6652], device='cuda:0')



# Step 4 — Now lets build the triton kernel

# Softmax uses reduction internally
# tl.max() → to find the maximum element 
# tl.sum() → to calculate the sum of the exponentials
# tl.exp() → to calculate the exponential

# in kernel we will process every row as separate program

import triton
import triton.language as tl

@triton.jit
def softmax_kernel(input_ptr, output_ptr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * N + cols

    mask = cols < N

    x = tl.load(input_ptr + offsets, mask=mask, other=float("-inf"))

    x_max = tl.max(x, axis=0)

    x = x - x_max

    numerator = tl.exp(x)

    denominator = tl.sum(numerator, axis=0)

    result = numerator / denominator

    tl.store(output_ptr + offsets, result, mask=mask)

#every triton program will calculate the softmax of every row
def main():
    M, N = 4096, 1024

    A = torch.randn((M, N), device="cuda", dtype=torch.float32)
    output = torch.empty_like(A)

    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)

    softmax_kernel[grid](A, output, N, BLOCK_SIZE)

    reference = torch.softmax(A, dim=1)

    correct = torch.allclose(output, reference, rtol=1e-4, atol=1e-4)

    print("Matrix shape:", A.shape)
    print("BLOCK_SIZE:", BLOCK_SIZE)
    print("Triton output (first row):", output[0, :5])
    print("PyTorch output (first row):", reference[0, :5])
    print("Correct:", correct)

    print("Row sum:", output[0].sum())

    # Warmup
    for _ in range(10):
        softmax_kernel[grid](A, output, N, BLOCK_SIZE)

    # Triton benchmark
    triton_latency = triton.testing.do_bench(
        lambda: softmax_kernel[grid](
            A, output, N, BLOCK_SIZE
        )
    )

    # PyTorch benchmark
    pytorch_latency = triton.testing.do_bench(
        lambda: torch.softmax(A, dim=1)
    )

    print("\n--- Performance Benchmark ---")
    print(f"Triton:  {triton_latency:.5f} ms")
    print(f"PyTorch: {pytorch_latency:.5f} ms")
    print(f"Speedup: {pytorch_latency / triton_latency:.2f}x")

    for num_warps in [4, 8]:
        latency = triton.testing.do_bench(
            lambda: softmax_kernel[grid](A, output, N, BLOCK_SIZE, num_warps=num_warps)
        )

        print(f"num_warps = {num_warps}")
        print(f"Latency: {latency:.5f} ms")
        print("-" * 25)


if __name__ == "__main__":
    main()


# initial output
# Matrix shape: torch.Size([4096, 1024])
# BLOCK_SIZE: 1024
# Triton output (first row): tensor([0.0002, 0.0002, 0.0020, 0.0009, 0.0009], device='cuda:0')
# PyTorch output (first row): tensor([0.0002, 0.0002, 0.0020, 0.0009, 0.0009], device='cuda:0')
# Correct: True
# Row sum: tensor(1., device='cuda:0')

# --- Performance Benchmark ---
# Triton:  0.32281 ms
# PyTorch: 0.32195 ms
# Speedup: 1.00x
# num_warps = 4
# Latency: 0.32253 ms
# -------------------------
# num_warps = 8
# Latency: 0.32244 ms
# -------------------------



# What did we learn?
# 1. More warps don't necessarily mean better performance.
# 2. Our kernel is correct and numerically stable.
# 3. PyTorch is already highly optimized.
# 4. Our basic Triton kernel has room for optimization, but we don't need to chase every microsecond right now.