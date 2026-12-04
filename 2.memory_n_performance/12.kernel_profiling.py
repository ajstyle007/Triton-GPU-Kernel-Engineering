import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(X, Y, Z, N: tl.constexpr,
               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    x = tl.load(X + offsets, mask=mask, other=0)
    y = tl.load(Y + offsets, mask=mask, other=0)
    z = x + y
    tl.store(Z + offsets, z, mask=mask)


def main():
    N = 10_000_000
    BLOCK_SIZE = 1024

    x = torch.randn(N, device="cuda", dtype=torch.float32)
    y = torch.randn(N, device="cuda", dtype=torch.float32)
    z = torch.empty_like(x)

    grid = (triton.cdiv(N, BLOCK_SIZE),)


     # Compile and warm up
    add_kernel[grid](x, y, z, N, BLOCK_SIZE)
    torch.cuda.synchronize()

    # Correctness
    expected = x + y
    print("Correct:", torch.allclose(z, expected))

    # Benchmark
    ms = triton.testing.do_bench(
        lambda: add_kernel[grid](x, y, z, N, BLOCK_SIZE)
    )


     # Theoretical memory traffic: read X + read Y + write Z
    bytes_moved = N * 3 * 4
    effective_gb_s = bytes_moved / (ms / 1000) / 1e9

    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Elements: {N:,}")
    print(f"Block size: {BLOCK_SIZE}")
    print(f"Programs: {grid[0]:,}")
    print(f"Time: {ms:.4f} ms")
    print(f"Effective bandwidth: {effective_gb_s:.2f} GB/s")


if __name__ == "__main__":
    main()


#  ncu --set basic --target-processes all python .\2.memory_n_performance\12.kernel_profiling.py

# 1. GPU profiling ka result
# NVIDIA GeForce RTX 2050 · Triton add_kernel
# Kernel duration
# 1.45 ms

# DRAM throughput
# 94.15%

# Compute throughput
# 1.92%

# Achieved occupancy
# 78.78%



# PS D:\deep learning\research_paper\GPU> ncu --set basic --kernel-name-base function --kernel-name "add_kernel" -o add_profile python .\2.memory_n_performance\12.kernel_profiling.py
# ==PROF== Connected to process 24248 (C:\Users\kumar\AppData\Local\Programs\Python\Python312\python.exe)
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# Correct: True
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# ==PROF== Profiling "add_kernel": 0%....50%....100% - 8 passes
# GPU: NVIDIA GeForce RTX 2050
# Elements: 10,000,000
# Block size: 1024
# Programs: 9,766
# Time: 1389.1287 ms
# Effective bandwidth: 0.09 GB/s
# ==PROF== Disconnected from process 24248
# ==PROF== Report: D:\deep learning\research_paper\GPU\add_profile.ncu-rep
# PS D:\deep learning\research_paper\GPU>

