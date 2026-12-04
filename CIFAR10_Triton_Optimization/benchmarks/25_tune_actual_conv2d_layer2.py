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

DEVICE = "cuda"
WARMUP = 50
ITERATIONS = 200

model = create_model(num_classes=10).to(DEVICE).eval()
conv = model.features[2].block[0][0]

x = torch.randn(16, 16, 24, 24, device=DEVICE)
weight = conv.weight.detach().contiguous()

def run_torch():
    return conv(x)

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

    return np.median(times)

configs = [
    (16, 8, 4),
    (16, 16, 4),
    (16, 32, 4),
    (32, 8, 4),
    (32, 16, 4),
    (32, 32, 4),
    (64, 8, 4),
    (64, 16, 4),
    (64, 32, 4),
    (128, 8, 4),
    (128, 16, 4),
    (128, 32, 4),
    (32, 16, 8),
    (64, 16, 8),
]

print("Warming up PyTorch...")
pytorch_time = benchmark(run_torch)
print(f"PyTorch median: {pytorch_time:.6f} ms")

results = []

for bm, bn, warps in configs:
    def run():
        return triton_conv2d_fp32_tiled(
            x, weight,
            stride=1,
            padding=0,
            BLOCK_M=bm,
            BLOCK_N=bn,
            num_warps=warps
        )

    try:
        output = run()
        torch.cuda.synchronize()

        with torch.inference_mode():
            reference = run_torch()

        error = (reference - output).abs().max().item()
        median = benchmark(run)
        speedup = pytorch_time / median

        results.append((speedup, median, bm, bn, warps, error))

        print(
            f"BM={bm:3d} BN={bn:2d} WARPS={warps} | "
            f"Median={median:.6f} ms | "
            f"Speedup={speedup:.3f}x | "
            f"MaxError={error:.8f}"
        )

    except Exception as e:
        print(f"Failed BM={bm}, BN={bn}, WARPS={warps}: {e}")

print("\n========== TOP CONFIGURATIONS ==========")

for row in sorted(results, reverse=True)[:5]:
    speedup, median, bm, bn, warps, error = row
    print(
        f"BM={bm}, BN={bn}, WARPS={warps} | "
        f"{median:.6f} ms | {speedup:.3f}x | "
        f"Error={error:.8f}"
    )
