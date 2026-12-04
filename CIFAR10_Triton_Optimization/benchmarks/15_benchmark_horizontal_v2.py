import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import triton.testing

from triton_kernels.depthwise_conv2d import triton_depthwise_conv2d
from triton_kernels.depthwise_horizontal_v2 import triton_depthwise_horizontal_v2

N, C, H, W = 16, 16, 64, 64

x = torch.randn(N, C, H, W, device="cuda")
weight = torch.randn(C, 1, 3, 3, device="cuda")

def run_direct():
    return triton_depthwise_conv2d(
        x, weight, stride=1, padding=1,
        BLOCK_SIZE=128, num_warps=4
    )

def run_v2():
    return triton_depthwise_horizontal_v2(
        x, weight, BLOCK_SIZE=128,
        OUTS_PER_THREAD=4, num_warps=4
    )

# Warmup
for _ in range(10):
    run_direct()
    run_v2()

torch.cuda.synchronize()

# Benchmark (output allocation included in both)
direct_ms = triton.testing.do_bench(run_direct, warmup=100, rep=300)
v2_ms = triton.testing.do_bench(run_v2, warmup=100, rep=300)

print(f"Direct: {direct_ms:.5f} ms")
print(f"V2:     {v2_ms:.5f} ms")
print(f"Speedup: {direct_ms / v2_ms:.3f}x")
