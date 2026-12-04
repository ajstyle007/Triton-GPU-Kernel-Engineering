
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.conv2d_gemm import triton_conv2d_gemm

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 50
ITERATIONS = 300

BM, BN, BK = 64, 64, 64
WARPS = 4


def benchmark(fn, name):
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

assert conv.bias is None, "This test currently assumes no convolution bias."

print("GPU:", torch.cuda.get_device_name())

# Actual MobileNet input
x = torch.randn(
    BATCH_SIZE, 3, 96, 96,
    device=DEVICE,
    dtype=torch.float32
).contiguous()

weight = conv.weight.detach().contiguous()

stride = conv.stride[0]
padding = conv.padding[0]

# FP16 conversion
x_half = x.half().contiguous()
weight_half = weight.half().contiguous()

# Triton launcher
def run_triton():
    return triton_conv2d_gemm(
        x_half,
        weight_half,
        stride=stride,
        padding=padding,
        BLOCK_M=BM,
        BLOCK_N=BN,
        BLOCK_K=BK,
        num_warps=WARPS
    )


def run_triton_with_conversion():
    input_half = x.half().contiguous()
    weight_half_local = weight.half().contiguous()

    return triton_conv2d_gemm(
        input_half,
        weight_half_local,
        stride=stride,
        padding=padding,
        BLOCK_M=BM,
        BLOCK_N=BN,
        BLOCK_K=BK,
        num_warps=WARPS
    )


# Correctness
with torch.inference_mode():
    pytorch_output = conv(x)
    triton_output = run_triton()

    error = (pytorch_output - triton_output).abs()

    print("\n========== CORRECTNESS ==========")
    print("PyTorch shape:", pytorch_output.shape)
    print("Triton shape:", triton_output.shape)
    print("Maximum error:", error.max().item())
    print("Mean error:", error.mean().item())
    print("RMSE:", torch.sqrt(torch.mean(error ** 2)).item())

    print(
        "Allclose:",
        torch.allclose(
            pytorch_output,
            triton_output,
            rtol=1e-2,
            atol=1e-2
        )
    )

# Benchmark
print("\n========== PERFORMANCE ==========")

with torch.inference_mode():
    pytorch_time = benchmark(
        lambda: conv(x),
        "PyTorch FP32 Conv2D"
    )

    triton_kernel_time = benchmark(
        run_triton,
        "Triton FP16 Kernel Only"
    )

    triton_total_time = benchmark(
        run_triton_with_conversion,
        "Triton Conversion + Kernel"
    )

print("\n========== COMPARISON ==========")
print(f"PyTorch:                 {pytorch_time:.6f} ms")
print(f"Triton kernel only:      {triton_kernel_time:.6f} ms")
print(f"Triton conversion+kernel:{triton_total_time:.6f} ms")

print(
    "Kernel-only speedup:",
    f"{pytorch_time / triton_kernel_time:.3f}x"
)

print(
    "End-to-end speedup:",
    f"{pytorch_time / triton_total_time:.3f}x"
)
