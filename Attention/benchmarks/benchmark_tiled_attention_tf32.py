import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import triton

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from triton_kernels.tiled_attention_tf32 import tiled_attention_tf32
from triton_kernels.naive_attention import triton_attention


# Configuration
DEVICE = "cuda"

B, H, N, D = 1, 1, 512, 64

WARMUP = 50
ITERATIONS = 300


print("GPU:", torch.cuda.get_device_name())


# 1. Generate input
q = torch.randn(B, H, N, D, device=DEVICE, dtype=torch.float32)
k = torch.randn_like(q)
v = torch.randn_like(q)


# 2. Define implementations
def run_pytorch():
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)

def run_naive():
    return triton_attention(q, k, v)

def run_tiled():
    return tiled_attention_tf32(q, k, v)


# 3. Correctness check
with torch.inference_mode():
    reference = run_pytorch()

    naive_output = run_naive()
    tiled_output = run_tiled()

torch.cuda.synchronize()

print("\n========== CORRECTNESS ==========")

for name, output in [
    ("Naive Triton", naive_output),
    ("Tiled Triton", tiled_output),
]:
    max_error = (reference - output).abs().max().item()

    correct = torch.allclose(reference, output, rtol=1e-4, atol=1e-5)

    print(f"\n{name}")
    print("Maximum error:", max_error)
    print("Correct:", correct)


# 4. Benchmark helper
def benchmark(fn, name):

    # Warmup
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()

    torch.cuda.synchronize()

    times = []

    # Measure GPU execution time
    with torch.inference_mode():
        for _ in range(ITERATIONS):

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            fn()
            end.record()

            end.synchronize()

            times.append(start.elapsed_time(end))

    times = np.array(times)

    avg = np.mean(times)
    median = np.median(times)
    p95 = np.percentile(times, 95)

    print(f"\n{name}")
    print(f"Average: {avg:.6f} ms")
    print(f"Median:  {median:.6f} ms")
    print(f"P95:     {p95:.6f} ms")

    return avg


# 5. Run benchmarks
print("\n========== ATTENTION BENCHMARK ==========")

pytorch_time = benchmark(run_pytorch, "PyTorch SDPA")
naive_time = benchmark(run_naive, "Naive Triton")
tiled_time = benchmark(run_tiled, "Tiled Triton")


# 6. Compare speedups
print("\n========== SPEEDUP COMPARISON ==========")

print(f"Naive vs PyTorch: {pytorch_time / naive_time:.3f}x")
print(f"Tiled vs PyTorch: {pytorch_time / tiled_time:.3f}x")
print(f"Tiled vs Naive:   {naive_time / tiled_time:.3f}x")
