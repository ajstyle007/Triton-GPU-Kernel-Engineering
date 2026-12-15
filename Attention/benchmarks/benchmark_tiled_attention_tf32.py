import os
import sys
import torch
import torch.nn.functional as F
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from triton_kernels.tiled_attention_tf32 import tiled_attention_tf32
from triton_kernels.naive_attention import triton_attention


# Configuration
DEVICE = "cuda"

B, H, D = 1, 1, 64
# B, H, D = 4, 8, 64
# SEQUENCE_LENGTHS = [128, 256, 512, 1024]
SEQUENCE_LENGTHS = [1024]

WARMUP = 50
ITERATIONS = 300

print("GPU:", torch.cuda.get_device_name())


# Benchmark helper
def benchmark(fn, name):

    # Warmup
    with torch.inference_mode():
        for _ in range(50):
            fn()

    torch.cuda.synchronize()

    REPEATS = 20
    ROUNDS = 50

    times = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    with torch.inference_mode():

        for _ in range(ROUNDS):

            start.record()

            for _ in range(REPEATS):
                fn()

            end.record()
            end.synchronize()

            elapsed = start.elapsed_time(end) / REPEATS
            times.append(elapsed)

    times = np.array(times)

    avg = np.mean(times)
    median = np.median(times)
    p95 = np.percentile(times, 95)

    print(f"\n{name}")
    print(f"Average: {avg:.6f} ms")
    print(f"Median:  {median:.6f} ms")
    print(f"P95:     {p95:.6f} ms")

    return {
        "avg": avg,
        "median": median,
        "p95": p95
    }



# Results storage
all_results = []


# Sequence length sweep
for N in SEQUENCE_LENGTHS:

    print("\n" + "=" * 55)
    print(f"SEQUENCE LENGTH: N={N}, D={D}")
    print("=" * 55)

    # Generate input
    q = torch.randn(B, H, N, D, device=DEVICE, dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    # Implementations
    def run_pytorch():
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def run_naive():
        return triton_attention(q, k, v)

    def run_tiled():
        return tiled_attention_tf32(q, k, v, BLOCK_M=64, BLOCK_N=64, BLOCK_D=64, num_stages=1)

    # Correctness
    with torch.inference_mode():
        reference = run_pytorch()
        naive_output = run_naive()
        tiled_output = run_tiled()

    torch.cuda.synchronize()

    print("\n---------- CORRECTNESS ----------")

    correctness = {}

    for name, output in [("Naive Triton", naive_output), ("Tiled Triton", tiled_output)]:
        max_error = (reference - output).abs().max().item()

        correct = torch.allclose(reference, output, rtol=1e-4, atol=1e-5)

        correctness[name] = correct

        print(f"\n{name}")
        print(f"Maximum error: {max_error:.8e}")
        print(f"Correct: {correct}")

    # Benchmark
    print("\n---------- BENCHMARK ----------")

    pytorch_result = benchmark(run_pytorch, "PyTorch")
    naive_result = benchmark(run_naive, "Naive")
    tiled_result = benchmark(run_tiled, "Tiled")

    # Speedup
    pytorch_avg = pytorch_result["avg"]
    naive_avg = naive_result["avg"]
    tiled_avg = tiled_result["avg"]

    pytorch_speedup = pytorch_avg / tiled_avg
    naive_speedup = naive_avg / tiled_avg

    print("\n---------- SPEEDUP ----------")
    print(f"Tiled vs PyTorch: {pytorch_speedup:.3f}x")
    print(f"Tiled vs Naive:   {naive_speedup:.3f}x")

    all_results.append({
        "N": N,
        "PT avg": pytorch_avg,
        "Naive avg": naive_avg,
        "Tiled avg": tiled_avg,
        "PT speedup": pytorch_speedup,
        "Naive speedup": naive_speedup,
        "Tiled correct": correctness["Tiled Triton"]
    })


# Final summary
print("\n\n" + "=" * 90)
print("FINAL SEQUENCE LENGTH SCALING RESULTS")
print("=" * 90)

print(
    f"{'N':>6} | {'PyTorch':>12} | {'Naive':>12} | "
    f"{'Tiled':>12} | {'PT Speedup':>12} | {'Correct':>8}"
)

print("-" * 90)

for r in all_results:
    print(
        f"{r['N']:>6} | "
        f"{r['PT avg']:>10.6f} ms | "
        f"{r['Naive avg']:>10.6f} ms | "
        f"{r['Tiled avg']:>10.6f} ms | "
        f"{r['PT speedup']:>11.3f}x | "
        f"{str(r['Tiled correct']):>8}"
    )

print("=" * 90)
