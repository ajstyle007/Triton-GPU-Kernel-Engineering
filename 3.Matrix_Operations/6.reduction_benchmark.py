
import torch
import triton
import triton.language as tl


# Row-wise sum kernel
@triton.jit
def row_sum_kernel(input_ptr, output_ptr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * N + cols

    mask = cols < N

    x = tl.load(input_ptr + offsets, mask=mask, other=0)

    result = tl.sum(x, axis=0)

    tl.store(output_ptr + row, result)


def main():

    # Matrix size
    M, N = 4096, 1024

    A = torch.randn((M, N), device="cuda", dtype=torch.float32)

    output = torch.empty((M,), device="cuda", dtype=torch.float32)

    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)

    # PyTorch reference
    reference = torch.sum(A, dim=1)

    print("Matrix shape:", A.shape)
    print("BLOCK_SIZE:", BLOCK_SIZE)
    print()

    # Benchmark different warp configurations
    for num_warps in [4, 8]:

        # Warmup / compilation
        row_sum_kernel[grid](A, output, N, BLOCK_SIZE, num_warps=num_warps)

        # Correctness
        correct = torch.allclose(output, reference, rtol=1e-4, atol=1e-4)

        # Benchmark
        latency = triton.testing.do_bench(
            lambda: row_sum_kernel[grid](A, output, N, BLOCK_SIZE, num_warps=num_warps
            )
        )

        print(f"num_warps = {num_warps}")
        print(f"Latency: {latency:.5f} ms")
        print(f"Correct: {correct}")
        print("-" * 30)


if __name__ == "__main__":
    main()


#output

# Matrix shape: torch.Size([4096, 1024])
# BLOCK_SIZE: 1024

# num_warps = 4
# Latency: 0.16475 ms
# Correct: True
# ------------------------------
# num_warps = 8
# Latency: 0.16381 ms
# Correct: True
# ------------------------------