# Ismein hum compare karenge:

# Same data ko repeatedly access karna.
# Data ka size badhana.
# Warm-up aur repeated runs ka timing par effect.

# Registers
# Thread ke liye very fast storage

# L1 / L2 Cache
# Recently accessed data ki copies rakh sakti hai

# Global Memory (VRAM)
# Large capacity, cache se generally higher latency

# Example: agar kernel x ko dobara read karta hai, toh data cache mein mil sakta hai. Isse VRAM tak jaane ki zaroorat kam ho sakti hai.

# Cache hit: requested data cache mein mil gaya.
# Cache miss: data us cache level mein nahi mila; doosre cache level ya memory se lana pad sakta hai.

import torch
import triton
import triton.language as tl

assert torch.cuda.is_available(), "CUDA GPU not available"

@triton.jit
def copy_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)

    tl.store(out_ptr + offsets, x, mask=mask)


def run_copy(x, out, block_size=1024):

    n = x.numel()
    grid = (triton.cdiv(n, block_size),)

    copy_kernel[grid](x, out, n, BLOCK_SIZE=block_size)


def benchmark(fn, warmup=10, iterations=50):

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
    # Approximate input sizes: 64 KB, 1 MB, 8 MB, 32 MB, 128 MB

    sizes = [16_384, 262_144, 2_097_152, 8_388_608, 33_554_432]

    print("GPU:", torch.cuda.get_device_name())

    print("-" * 78)

    print(
        f"{'Input size':>12} | {'Time (ms)':>12} | "
        f"{'Effective BW (GB/s)':>20}"
    )

    print("-" * 78)

    for n in sizes:
        x = torch.randn(n, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)

        # Verify correctness
        run_copy(x, out)
        torch.cuda.synchronize()

        if not torch.equal(x, out):
            print(f"Correctness failed for N={n}")
            continue

        # Same input and output buffers reused across iterations
        time_ms = benchmark(lambda: run_copy(x, out))

        # Nominal traffic: read input + write output
        total_bytes = n * 4 * 2
        bandwidth_gbs = total_bytes / (time_ms / 1000) / 1e9

        size_mb = n * 4 / (1024 ** 2)

        print(
            f"{size_mb:>9.2f} MB | "
            f"{time_ms:>12.4f} | "
            f"{bandwidth_gbs:>20.2f}"
        )

        del x, out

        torch.cuda.synchronize()


if __name__ == "__main__":
    main()