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
BATCH_SIZE = 16
WARMUP = 100
ITERATIONS = 500

model = create_model(num_classes=10).to(DEVICE)
model.eval()

conv = model.features[2].block[0][0]

x = torch.randn(
    BATCH_SIZE, 16, 24, 24,
    device=DEVICE,
    dtype=torch.float32
)

weight = conv.weight.detach().contiguous()

print("GPU:", torch.cuda.get_device_name())
print("Input:", x.shape)
print("Weight:", weight.shape)
print("Stride:", conv.stride)
print("Padding:", conv.padding)

with torch.inference_mode():
    pytorch_output = conv(x)

    triton_output = triton_conv2d_fp32_tiled(
        x,
        weight,
        stride=conv.stride[0],
        padding=conv.padding[0],
        BLOCK_M=32,
        BLOCK_N=16,
        num_warps=4
    )

torch.cuda.synchronize()

error = (pytorch_output - triton_output).abs()

print("\n========== CORRECTNESS ==========")
print("Max error:", error.max().item())
print("Mean error:", error.mean().item())
print(
    "Allclose:",
    torch.allclose(
        pytorch_output,
        triton_output,
        rtol=1e-4,
        atol=1e-5
    )
)


def benchmark(fn, name):
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    times = []

    with torch.inference_mode():
        for _ in range(ITERATIONS):
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))

    times = np.array(times)

    print(f"\n{name}")
    print(f"Average: {times.mean():.6f} ms")
    print(f"Median:  {np.median(times):.6f} ms")
    print(f"P95:     {np.percentile(times, 95):.6f} ms")

    return np.median(times)


print("\n========== PERFORMANCE ==========")

pytorch_time = benchmark(
    lambda: conv(x),
    "PyTorch Conv2D"
)

triton_time = benchmark(
    lambda: triton_conv2d_fp32_tiled(
        x, weight,
        stride=conv.stride[0],
        padding=conv.padding[0],
        BLOCK_M=32,
        BLOCK_N=16,
        num_warps=4
    ),
    "Triton Tiled Conv2D"
)

print("\n========== COMPARISON ==========")
print(f"PyTorch median: {pytorch_time:.6f} ms")
print(f"Triton median:  {triton_time:.6f} ms")
print(f"Speedup:        {pytorch_time / triton_time:.3f}x")
