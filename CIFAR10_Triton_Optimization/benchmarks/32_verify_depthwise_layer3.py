import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from torch import nn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.depthwise_conv2d import triton_depthwise_conv2d

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 200
ITERATIONS = 500
ROUNDS = 7

# LAYER_NAME = "features.1.block.0.0"
# LAYER_NAME = "features.4.block.1.0"
# LAYER_NAME = "features.3.block.1.0"
LAYER_NAME = "features.3.block.1.0"

# 1. Load model
model = create_model(num_classes=10).to(DEVICE).eval()
layer = model.get_submodule(LAYER_NAME)

# 2. Capture the actual input to the depthwise layer
captured = {}

def save_input(module, inputs):
    captured["x"] = inputs[0].detach()

hook = layer.register_forward_pre_hook(save_input)

x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)

with torch.inference_mode():
    model(x)

hook.remove()

input_tensor = captured["x"].contiguous()
weight = layer.weight.detach().contiguous()

print("Layer:", LAYER_NAME)
print("Input:", tuple(input_tensor.shape))
print("Weight:", tuple(weight.shape))
print("Stride:", layer.stride)
print("Padding:", layer.padding)

# 3. Define implementations
def run_pytorch():
    return layer(input_tensor)

def run_triton():
    return triton_depthwise_conv2d(
        input_tensor,
        weight,
        stride=layer.stride[0],
        padding=layer.padding[0],
        BLOCK_SIZE=128,
        num_warps=1
    )

# 4. Correctness
with torch.inference_mode():
    pytorch_output = run_pytorch()
    triton_output = run_triton()

torch.cuda.synchronize()

max_error = (pytorch_output - triton_output).abs().max().item()
mean_error = (pytorch_output - triton_output).abs().mean().item()

print("\n===== CORRECTNESS =====")
print("PyTorch output:", tuple(pytorch_output.shape))
print("Triton output: ", tuple(triton_output.shape))
print("Max error:", max_error)
print("Mean error:", mean_error)
print("Allclose:", torch.allclose(
    pytorch_output, triton_output, rtol=1e-4, atol=1e-5
))

# 5. Benchmark helper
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

    return np.array([
        start.elapsed_time(end)
        for start, end in zip(starts, ends)
    ])

# 6. Paired benchmark
results = {
    "PyTorch": [],
    "Triton": []
}

print("\n===== BENCHMARK =====")

for round_idx in range(ROUNDS):
    print(f"\nRound {round_idx + 1}")

    if round_idx % 2 == 0:
        order = [
            ("PyTorch", run_pytorch),
            ("Triton", run_triton)
        ]
    else:
        order = [
            ("Triton", run_triton),
            ("PyTorch", run_pytorch)
        ]

    for name, fn in order:
        times = benchmark(fn)
        results[name].extend(times)

        print(f"{name}: median={np.median(times):.6f} ms")

# 7. Final comparison
pytorch_times = np.array(results["PyTorch"])
triton_times = np.array(results["Triton"])

pytorch_median = np.median(pytorch_times)
triton_median = np.median(triton_times)

print("\n===== FINAL RESULTS =====")
print(f"PyTorch median: {pytorch_median:.6f} ms")
print(f"Triton median:  {triton_median:.6f} ms")
print(f"PyTorch P95:    {np.percentile(pytorch_times, 95):.6f} ms")
print(f"Triton P95:     {np.percentile(triton_times, 95):.6f} ms")
print(f"Speedup:        {pytorch_median / triton_median:.3f}x")