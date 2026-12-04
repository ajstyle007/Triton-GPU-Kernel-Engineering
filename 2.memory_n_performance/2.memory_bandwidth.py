# Memory bandwidth ka matlab hai GPU per second kitna data move kar raha hai.

# Formula:
# Bandwidth (GB/s)=   Bytes transferred / Time (seconds)×10^9

# ​Vector addition ke liye:
# Read x   = 4 bytes per element
# Read y   = 4 bytes per element
# Write out= 4 bytes per element
# ------------------------------
# Total    = 12 bytes per element

# 10 million FP32 elements ke liye nominal data traffic: 10^7 × 12 = 120 MB

# Agar kernel roughly 1 ms leta hai, toh effective bandwidth approximately 120 GB/s hogi, decimal units use karte hue.

# Ye nominal traffic-based estimate hai; actual DRAM traffic caching ki wajah se different ho sakta hai.

# Is baar hum check karenge ki BLOCK_SIZE change karne se GPU memory bandwidth par kya effect padta hai.

import torch
import triton
import triton.language as tl

assert torch.cuda.is_available(), "CUDA GPU not available"

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)

    result = x + y

    tl.store(out_ptr + offsets, result, mask=mask)


def run_add(x, y, block_size):
    n = x.numel()
    out = torch.empty_like(x)

    grid = (triton.cdiv(n, block_size),)

    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size)

    return out


def benchmark(fn, warmup=20, iterations=100):
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(iterations):
        fn()

    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iterations


def main():
    N = 10_000_000

    x = torch.randn(N, device="cuda", dtype=torch.float32)
    y = torch.randn(N, device="cuda", dtype=torch.float32)

    # Read x + read y + write output = 12 bytes per element
    total_bytes = N * 12

    block_sizes = [128, 256, 512, 1024, 2048, 4096]

    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Elements: {N:,}")
    print(f"Nominal data traffic: {total_bytes / 1e6:.1f} MB")
    print("-" * 75)
    print(f"{'BLOCK_SIZE':>12} | {'Time (ms)':>12} | {'Bandwidth (GB/s)':>18}")
    print("-" * 75)


    for block_size in block_sizes:
        # Correctness check
        out = run_add(x, y, block_size)

        if not torch.allclose(out, x + y, rtol=1e-5, atol=1e-5):
            print(f"BLOCK_SIZE={block_size}: correctness failed")
            continue

        # Benchmark
        time_ms = benchmark(lambda: run_add(x, y, block_size))

        # Convert milliseconds to seconds
        time_seconds = time_ms / 1000

        # Decimal GB/s, using nominal traffic
        bandwidth_gbs = total_bytes / time_seconds / 1e9

        print(
            f"{block_size:>12} | "
            f"{time_ms:>12.4f} | "
            f"{bandwidth_gbs:>18.2f}"
        )

if __name__ == "__main__":
    main()


# GPU: NVIDIA GeForce RTX 2050
# Elements: 10,000,000
# Nominal data traffic: 120.0 MB
# ---------------------------------------------------------------------------
#   BLOCK_SIZE |    Time (ms) |   Bandwidth (GB/s)
# ---------------------------------------------------------------------------
#          128 |       1.1403 |             105.23
#          256 |       1.1437 |             104.92
#          512 |       1.1377 |             105.47
#         1024 |       1.1415 |             105.12
#         2048 |       1.1455 |             104.75
#         4096 |       1.1451 |             104.79