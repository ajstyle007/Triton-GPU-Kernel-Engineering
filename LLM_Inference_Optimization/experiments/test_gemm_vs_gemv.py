import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
import statistics

def benchmark(fn, warmup=20, runs=30, iterations=50):
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()
    times = []

    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(iterations):
            fn()

        end.record()
        torch.cuda.synchronize()

        times.append(start.elapsed_time(end) / iterations)

    return {
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "std": statistics.stdev(times),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    device = "cuda"
    dtype = torch.float32

    # Weight matrix: [4096, 4096]
    K = 4096
    N = 4096

    W = torch.randn(N, K, device=device, dtype=dtype)

    # Different token batch sizes
    batch_sizes = [1, 8, 32, 48, 64, 80, 96, 128]

    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Weight shape: {W.shape}")
    print(f"Dtype: {dtype}")

    print("\n========== GEMV vs GEMM ==========")

    for M in batch_sizes:
        X = torch.randn(M, K, device=device, dtype=dtype)

        def run():
            return torch.nn.functional.linear(X, W)

        result = benchmark(run)

        median = result["median"]
        tokens_per_sec = M / (median / 1000)

        print(
            f"M={M:3d} | "
            f"Median: {median:.4f} ms | "
            f"Tokens/sec: {tokens_per_sec:.2f} | "
            f"Std: {result['std']:.4f} ms"
        )


if __name__ == "__main__":
    main()
