import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import torch
import torch.nn.functional as F
import numpy as np

from triton_kernels.tiled_attention import tiled_attention

DEVICE = "cuda"

B, H, N, D = 1, 1, 512, 64

WARMUP = 50
ITERATIONS = 300

CONFIGS = [
    {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_D": 64},
    {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_D": 64},
    {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_D": 64},
]

# --------------------------------------------------
# 1. Generate input
# --------------------------------------------------

torch.manual_seed(42)

q = torch.randn(B, H, N, D, device=DEVICE, dtype=torch.float32)
k = torch.randn_like(q)
v = torch.randn_like(q)

# --------------------------------------------------
# 2. PyTorch reference
# --------------------------------------------------

with torch.inference_mode():
    reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)


# --------------------------------------------------
# 3. Benchmark helper
# --------------------------------------------------

def benchmark(fn):

    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()

    torch.cuda.synchronize()

    starts = []
    ends = []

    with torch.inference_mode():
        for _ in range(ITERATIONS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            fn()
            end.record()

            starts.append(start)
            ends.append(end)

    torch.cuda.synchronize()

    times = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])

    return (np.mean(times), np.median(times), np.percentile(times, 95))


# --------------------------------------------------
# 4. Test configurations
# --------------------------------------------------

results = []

print("\n========== TILE CONFIGURATION TUNING ==========")

for config in CONFIGS:

    BM = config["BLOCK_M"]
    BN = config["BLOCK_N"]
    BD = config["BLOCK_D"]

    print(f"\nTesting BM={BM}, BN={BN}, BD={BD}")

    def run_kernel():
        return tiled_attention(q, k, v, BLOCK_M=BM, BLOCK_N=BN, BLOCK_D=BD)

    # Correctness
    with torch.inference_mode():
        output = run_kernel()

    torch.cuda.synchronize()

    max_error = (reference - output).abs().max().item()

    correct = torch.allclose(reference, output, rtol=1e-4, atol=1e-5,)

    print("Maximum error:", max_error)
    print("Correct:", correct)

    if not correct:
        print("Skipping invalid configuration.")
        continue

    # Benchmark
    avg, median, p95 = benchmark(run_kernel)

    print(f"Average: {avg:.6f} ms")
    print(f"Median:  {median:.6f} ms")
    print(f"P95:     {p95:.6f} ms")

    results.append({
        "BM": BM,
        "BN": BN,
        "Average": avg,
        "Median": median,
        "P95": p95,
    })


# --------------------------------------------------
# 5. Final comparison
# --------------------------------------------------

print("\n========== FINAL RESULTS ==========")

for result in results:
    print(
        f"BM={result['BM']:2}, BN={result['BN']:2} | "
        f"Avg={result['Average']:.6f} ms | "
        f"Median={result['Median']:.6f} ms | "
        f"P95={result['P95']:.6f} ms"
    )

if results:
    best = min(results, key=lambda x: x["Average"])

    print("\n========== BEST CONFIGURATION ==========")
    print("BLOCK_M:", best["BM"])
    print("BLOCK_N:", best["BN"])
    print("Average:", best["Average"], "ms")
