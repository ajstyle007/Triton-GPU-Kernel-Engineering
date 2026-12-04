import os
import sys
import torch
import torch.nn.functional as F
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)


from models.model import create_model
from triton_kernels.conv2d_module import replace_conv2d_with_triton

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 100
ITERATIONS = 500

pytorch_model = create_model(num_classes=10).to(DEVICE).eval()

triton_model = create_model(num_classes=10).to(DEVICE).eval()
triton_model.load_state_dict(pytorch_model.state_dict())

replace_conv2d_with_triton(
    triton_model,
    "features.2.block.0.0"
)

x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)


def benchmark(model, name):
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)

    torch.cuda.synchronize()

    times = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    with torch.inference_mode():
        for _ in range(ITERATIONS):
            start.record()
            model(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))

    times = np.array(times)

    print(f"\n{name}")
    print(f"Average: {times.mean():.6f} ms")
    print(f"Median:  {np.median(times):.6f} ms")
    print(f"P95:     {np.percentile(times, 95):.6f} ms")

    return np.median(times)


with torch.inference_mode():
    pytorch_output = pytorch_model(x)
    triton_output = triton_model(x)

torch.cuda.synchronize()

print("Maximum error:",
      (pytorch_output - triton_output).abs().max().item())

# Warm up both before measuring.
benchmark(pytorch_model, "PyTorch warmup")
benchmark(triton_model, "Triton warmup")

pytorch_time = benchmark(pytorch_model, "PyTorch Model")
triton_time = benchmark(triton_model, "Triton Hybrid Model")

print("\n========== COMPARISON ==========")
print(f"PyTorch: {pytorch_time:.6f} ms")
print(f"Triton:  {triton_time:.6f} ms")
print(f"Speedup: {pytorch_time / triton_time:.3f}x")
