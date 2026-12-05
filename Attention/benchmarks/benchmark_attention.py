import os
import sys
import time
import importlib.util

import torch
import torch.nn.functional as F
import numpy as np

# Attention folder root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load our Triton kernel without conflicting with the installed triton package
kernel_path = os.path.join(BASE_DIR, "triton", "naive_attention.py")

spec = importlib.util.spec_from_file_location("naive_attention", kernel_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

triton_attention = module.triton_attention


DEVICE = "cuda"
B, H, N, D = 1, 1, 128, 64
WARMUP = 50
ITERATIONS = 300

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

q = torch.randn(B, H, N, D, device=DEVICE)
k = torch.randn_like(q)
v = torch.randn_like(q)


def pytorch_fn():
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=True
    )


def triton_fn():
    return triton_attention(q, k, v)


def benchmark(fn, name):
    # Warm-up (also triggers Triton compilation)
    for _ in range(WARMUP):
        fn()

    torch.cuda.synchronize()

    starts = []
    ends = []

    for _ in range(ITERATIONS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        fn()
        end.record()

        starts.append(start)
        ends.append(end)

    torch.cuda.synchronize()

    times = np.array([
        start.elapsed_time(end)
        for start, end in zip(starts, ends)
    ])

    print(f"\n{name}")
    print(f"Average: {times.mean():.6f} ms")
    print(f"Median:  {np.median(times):.6f} ms")
    print(f"P95:     {np.percentile(times, 95):.6f} ms")

    return times.mean()


if __name__ == "__main__":
    with torch.inference_mode():
        # Correctness first
        pytorch_output = pytorch_fn()
        triton_output = triton_fn()

        torch.cuda.synchronize()

        max_error = (pytorch_output - triton_output).abs().max().item()

        print("========== CORRECTNESS ==========")
        print("Maximum error:", max_error)
        print("Allclose:", torch.allclose(pytorch_output, triton_output, rtol=1e-4, atol=1e-5))

        print("\n========== BENCHMARK ==========")

        pytorch_time = benchmark(pytorch_fn, "PyTorch SDPA")
        triton_time = benchmark(triton_fn, "Naive Triton")

        print("\n========== COMPARISON ==========")
        print(f"PyTorch: {pytorch_time:.6f} ms")
        print(f"Triton:  {triton_time:.6f} ms")
        print(f"Speedup: {pytorch_time / triton_time:.3f}x")



# ========== CORRECTNESS ==========
# Maximum error: 1.1324882507324219e-06
# Allclose: True

# ========== BENCHMARK ==========

# PyTorch SDPA
# Average: 0.053748 ms
# Median:  0.052224 ms
# P95:     0.060416 ms

# Naive Triton
# Average: 0.088759 ms
# Median:  0.079232 ms
# P95:     0.112843 ms

# ========== COMPARISON ==========
# PyTorch: 0.053748 ms
# Triton:  0.088759 ms
# Speedup: 0.606x