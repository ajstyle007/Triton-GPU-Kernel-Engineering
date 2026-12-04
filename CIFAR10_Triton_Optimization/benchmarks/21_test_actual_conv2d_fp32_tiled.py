
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.conv2d import triton_conv2d
from triton_kernels.conv2d_fp32_tiled import triton_conv2d_fp32_tiled

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 50
ITERATIONS = 300


def benchmark(fn, name):
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()

        torch.cuda.synchronize()

        starts, ends = [], []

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
        s.elapsed_time(e) for s, e in zip(starts, ends)
    ])

    print(f"\n{name}")
    print(f"Average: {times.mean():.6f} ms")
    print(f"Median:  {np.median(times):.6f} ms")
    print(f"P95:     {np.percentile(times, 95):.6f} ms")

    return times.mean()


# Load model
model = create_model(num_classes=10).to(DEVICE)

checkpoint = os.path.join(
    BASE_DIR, "models", "mobilenet_cifar10.pth"
)

model.load_state_dict(
    torch.load(checkpoint, map_location=DEVICE, weights_only=True)
)

model.eval()

conv = model.features[0][0]

x = torch.randn(
    BATCH_SIZE, 3, 96, 96,
    device=DEVICE,
    dtype=torch.float32
).contiguous()

weight = conv.weight.detach().contiguous()

stride = conv.stride[0]
padding = conv.padding[0]

print("GPU:", torch.cuda.get_device_name())
print("Input:", x.shape)
print("Weight:", weight.shape)

# PyTorch reference
with torch.inference_mode():
    reference = conv(x)

# Existing direct Triton
def run_direct():
    return triton_conv2d(
        x, weight,
        stride=stride,
        padding=padding,
        block_size=128
    )

# New tiled Triton
def run_tiled():
    return triton_conv2d_fp32_tiled(
        x, weight,
        stride=stride,
        padding=padding,
        BLOCK_M=128,
        BLOCK_N=16,
        num_warps=4
    )


# Correctness
print("\n========== CORRECTNESS ==========")

for name, fn in [
    ("Direct Triton", run_direct),
    ("Tiled Triton", run_tiled)
]:
    with torch.inference_mode():
        output = fn()
        error = (reference - output).abs()

    print(f"\n{name}")
    print("Maximum error:", error.max().item())
    print("Mean error:", error.mean().item())
    print(
        "Allclose:",
        torch.allclose(reference, output, rtol=1e-4, atol=1e-5)
    )


# Performance
print("\n========== PERFORMANCE ==========")

pytorch_time = benchmark(
    lambda: conv(x),
    "PyTorch FP32 Conv2D"
)

direct_time = benchmark(
    run_direct,
    "Direct Triton FP32"
)

tiled_time = benchmark(
    run_tiled,
    "Tiled Triton FP32"
)

print("\n========== COMPARISON ==========")
print(f"PyTorch: {pytorch_time:.6f} ms")
print(f"Direct:  {direct_time:.6f} ms")
print(f"Tiled:   {tiled_time:.6f} ms")

print(f"Direct speedup: {pytorch_time / direct_time:.3f}x")
print(f"Tiled speedup:  {pytorch_time / tiled_time:.3f}x")
print(f"Tiled vs Direct: {direct_time / tiled_time:.3f}x")
