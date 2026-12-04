# In this experiment we will keep num_warps = 4 aur num_warps = 8 and compare them.
# BLOCK_SIZE = 256 will be same, So that at one time only one variable will change.

import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)

    result = x + y

    tl.store(out_ptr + offsets, result, mask=mask)


def benchmark(block_size, num_warps, x, y, out):
    n = x.numel()
    grid = (triton.cdiv(n, block_size),)

    # Compile and warm up
    compiled = add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size, num_warps=num_warps)

    for _ in range(100):
        add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size, num_warps=num_warps)


    torch.cuda.synchronize()

    # Benchmark using CUDA events
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    iterations = 100

    start.record()

    for _ in range(iterations):
        add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size, num_warps=num_warps)

    end.record()
    torch.cuda.synchronize()

    time_ms = start.elapsed_time(end) / iterations

    return time_ms, compiled.n_regs


def main():
    assert torch.cuda.is_available(), "CUDA GPU not available"

    n = 1_000_000

    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)

    configurations = [
        (128, 4),
        (256, 4),
        (512, 4),
        (1024, 4),
        (256, 8),
        (512, 8),
        (1024, 8),
    ]

    print("GPU:", torch.cuda.get_device_name())
    print(f"Elements: {n:,}")

    print("\nBenchmarking configurations...\n")

    results = []

    for block_size, num_warps in configurations:
        time_ms, registers = benchmark(block_size, num_warps, x, y, out)

        correct = torch.allclose(out, x + y)

        results.append((block_size, num_warps, time_ms, registers, correct))

    print(
    f"{'BLOCK':>8} | {'WARPS':>5} | "
    f"{'REG/THREAD':>10} | {'TIME (ms)':>10} | {'CORRECT':>7}"
    )
    print("-" * 58)

    for block, warps, time_ms, regs, correct in results:
        print(
            f"{block:8} | {warps:5} | "
            f"{regs:10} | {time_ms:10.5f} | {str(correct):>7}"
        )

    fastest = min(results, key=lambda row: row[2])

    print("\nFastest measured configuration:")
    print(f"BLOCK_SIZE = {fastest[0]}")
    print(f"num_warps  = {fastest[1]}")
    print(f"Time       = {fastest[2]:.5f} ms")



if __name__ == "__main__":
    main()



# GPU: NVIDIA GeForce RTX 2050
# Elements: 1,000,000

# Benchmarking configurations...

#    BLOCK | WARPS | REG/THREAD |  TIME (ms) | CORRECT
# ----------------------------------------------------------
#      128 |     4 |         12 |    0.11844 |    True

# Fastest measured configuration:
# BLOCK_SIZE = 128
# num_warps  = 4
# Time       = 0.11844 ms
#    BLOCK | WARPS | REG/THREAD |  TIME (ms) | CORRECT
# ----------------------------------------------------------
#      128 |     4 |         12 |    0.11844 |    True
#      256 |     4 |         14 |    0.11746 |    True

# Fastest measured configuration:
# BLOCK_SIZE = 256
# num_warps  = 4
# Time       = 0.11746 ms
#    BLOCK | WARPS | REG/THREAD |  TIME (ms) | CORRECT
# ----------------------------------------------------------
#      128 |     4 |         12 |    0.11844 |    True
#      256 |     4 |         14 |    0.11746 |    True
#      512 |     4 |         18 |    0.11700 |    True

# Fastest measured configuration:
# BLOCK_SIZE = 512
# num_warps  = 4
# Time       = 0.11700 ms
#    BLOCK | WARPS | REG/THREAD |  TIME (ms) | CORRECT
# ----------------------------------------------------------
#      128 |     4 |         12 |    0.11844 |    True
#      256 |     4 |         14 |    0.11746 |    True
#      512 |     4 |         18 |    0.11700 |    True
#     1024 |     4 |         26 |    0.11678 |    True

# Fastest measured configuration:
# BLOCK_SIZE = 1024
# num_warps  = 4
# Time       = 0.11678 ms
#    BLOCK | WARPS | REG/THREAD |  TIME (ms) | CORRECT
# ----------------------------------------------------------
#      128 |     4 |         12 |    0.11844 |    True
#      256 |     4 |         14 |    0.11746 |    True
#      512 |     4 |         18 |    0.11700 |    True
#     1024 |     4 |         26 |    0.11678 |    True
#      256 |     8 |         12 |    0.11857 |    True

# Fastest measured configuration:
# BLOCK_SIZE = 1024
# num_warps  = 4
# Time       = 0.11678 ms
#    BLOCK | WARPS | REG/THREAD |  TIME (ms) | CORRECT
# ----------------------------------------------------------
#      128 |     4 |         12 |    0.11844 |    True
#      256 |     4 |         14 |    0.11746 |    True
#      512 |     4 |         18 |    0.11700 |    True
#     1024 |     4 |         26 |    0.11678 |    True
#      256 |     8 |         12 |    0.11857 |    True
#      512 |     8 |         14 |    0.11696 |    True

# Fastest measured configuration:
# BLOCK_SIZE = 1024
# num_warps  = 4
# Time       = 0.11678 ms
#    BLOCK | WARPS | REG/THREAD |  TIME (ms) | CORRECT
# ----------------------------------------------------------
#      128 |     4 |         12 |    0.11844 |    True
#      256 |     4 |         14 |    0.11746 |    True
#      512 |     4 |         18 |    0.11700 |    True
#     1024 |     4 |         26 |    0.11678 |    True
#      256 |     8 |         12 |    0.11857 |    True
#      512 |     8 |         14 |    0.11696 |    True
#     1024 |     8 |         18 |    0.11736 |    True

# Fastest measured configuration:
# BLOCK_SIZE = 1024
# num_warps  = 4
# Time       = 0.11678 ms