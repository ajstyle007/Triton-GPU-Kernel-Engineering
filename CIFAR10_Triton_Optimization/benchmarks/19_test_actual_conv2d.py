import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.conv2d import triton_conv2d

DEVICE = "cuda"

BATCH_SIZE = 16
WARMUP = 50
ITERATIONS = 300

# Load model
model = create_model(num_classes=10).to(DEVICE)

checkpoint_path = os.path.join(
    BASE_DIR, "models", "mobilenet_cifar10.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

# Actual stem convolution
conv = model.features[0][0]

# Generate actual-shape input
torch.manual_seed(42)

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
print("Stride:", stride)
print("Padding:", padding)

# PyTorch reference
with torch.inference_mode():
    pytorch_output = F.conv2d(
        x, weight,
        stride=stride,
        padding=padding
    )

# Triton output
with torch.inference_mode():
    triton_output = triton_conv2d(
        x, weight,
        stride=stride,
        padding=padding,
        block_size=128
    )

torch.cuda.synchronize()

# Correctness
diff = (pytorch_output - triton_output).abs()

print("\n========== CORRECTNESS ==========")
print("PyTorch shape:", pytorch_output.shape)
print("Triton shape:", triton_output.shape)
print("Maximum error:", diff.max().item())
print("Mean error:", diff.mean().item())

print(
    "Allclose:",
    torch.allclose(
        pytorch_output,
        triton_output,
        rtol=1e-4,
        atol=1e-4
    )
)


# Benchmark helper
def benchmark(fn, name):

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

    times = np.array([
        start.elapsed_time(end)
        for start, end in zip(starts, ends)
    ])

    print(f"\n{name}")
    print(f"Average: {times.mean():.6f} ms")
    print(f"Median:  {np.median(times):.6f} ms")
    print(f"P95:     {np.percentile(times, 95):.6f} ms")

    return times.mean()


# Benchmark
print("\n========== PERFORMANCE ==========")

pytorch_time = benchmark(
    lambda: F.conv2d(
        x, weight,
        stride=stride,
        padding=padding
    ),
    "PyTorch Conv2D"
)

triton_time = benchmark(
    lambda: triton_conv2d(
        x, weight,
        stride=stride,
        padding=padding,
        block_size=128
    ),
    "Triton Direct Conv2D"
)

print("\n========== COMPARISON ==========")
print(f"PyTorch: {pytorch_time:.6f} ms")
print(f"Triton:  {triton_time:.6f} ms")
print(f"Speedup: {pytorch_time / triton_time:.3f}x")
