
import os
import sys
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.conv2d_fp32_tiled import triton_conv2d_fp32_tiled

WARMUP = 100
ITERATIONS = 500

model = create_model(num_classes=10).cuda().eval()
conv = model.features[2].block[0][0]

x = torch.randn(16, 16, 24, 24, device="cuda")
weight = conv.weight.detach().contiguous()

def run_torch():
    return conv(x)

def run_triton():
    return triton_conv2d_fp32_tiled(
        x, weight,
        stride=1,
        padding=0,
        BLOCK_M=128,
        BLOCK_N=16,
        num_warps=4
    )

def benchmark(fn):
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()

    torch.cuda.synchronize()
    times = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    with torch.inference_mode():
        for _ in range(ITERATIONS):
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))

    return np.array(times)

with torch.inference_mode():
    ref = run_torch()
    out = run_triton()

error = (ref - out).abs()

print("Max error:", error.max().item())
print("Allclose:", torch.allclose(ref, out, rtol=1e-4, atol=1e-5))

# Alternate benchmark order to reduce order bias.
results = {"PyTorch": [], "Triton": []}

for i in range(3):
    order = (
        [("PyTorch", run_torch), ("Triton", run_triton)]
        if i % 2 == 0
        else [("Triton", run_triton), ("PyTorch", run_torch)]
    )

    for name, fn in order:
        results[name].extend(benchmark(fn))

for name, values in results.items():
    values = np.array(values)
    print(f"\n{name}")
    print(f"Median: {np.median(values):.6f} ms")
    print(f"P95:    {np.percentile(values, 95):.6f} ms")

torch_median = np.median(results["PyTorch"])
triton_median = np.median(results["Triton"])

print("\nSpeedup:", round(torch_median / triton_median, 3), "x")
