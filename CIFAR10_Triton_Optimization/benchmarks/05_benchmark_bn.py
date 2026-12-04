import os
import sys
import torch
import numpy as np
import triton

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.batch_norm import batch_norm_kernel

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 50
ITERATIONS = 300
BLOCK_SIZE = 1024

# 1. Load model
model = create_model(num_classes=10).to(DEVICE)

checkpoint = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))

model.eval()

conv = model.features[0][0]
bn = model.features[0][1]

print(model.features[0])
# print(model.features[0][0])
# Conv2d(3, 16, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
# print(model.features[0][1])
# BatchNorm2d(16, eps=0.001, momentum=0.01, affine=True, track_running_stats=True)
# print(model.features[0][2])
# Hardswish()

print("GPU:", torch.cuda.get_device_name())
# GPU: NVIDIA GeForce RTX 2050

# 2. Generate input and convolution output
with torch.inference_mode():
    x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)
    conv_output = conv(x)


print(conv_output.shape)
N, C, H, W = conv_output.shape
# print(N, C, H, W)
N_ELEMENTS = conv_output.numel()
# print(N_ELEMENTS)

# 3. Precompute BatchNorm parameters
print(bn.weight)
print(bn.running_var) # variance
print(bn.eps)
print(bn.bias)
print(bn.running_mean) # mean

scale = bn.weight.detach() * torch.rsqrt(bn.running_var.detach() + bn.eps)

shift = bn.bias.detach() - bn.running_mean.detach() * scale

# BatchNorm inference ka mathematics
# Evaluation mode mein BatchNorm ke liye running mean aur variance already available hote hain.

# y = gamma * ({x-mu} / {sqrt{sigma^2+ epsilon})+ beta

# scale = gamma / {sqrt{sigma^2+epsilon}}
# shift = beta - mu * scale

# y = x * scale + shift


triton_output = torch.empty_like(conv_output)

# 4. Triton kernel launcher
# def run_triton():
#     grid = (triton.cdiv(N_ELEMENTS, BLOCK_SIZE),)

#     batch_norm_kernel[grid](conv_output, scale, shift, triton_output, N_ELEMENTS, C, H * W, BLOCK_SIZE)

def run_triton():
    output = torch.empty_like(conv_output)

    grid = (triton.cdiv(N_ELEMENTS, BLOCK_SIZE),)

    batch_norm_kernel[grid](conv_output, scale, shift, output, N_ELEMENTS, C, H * W, BLOCK_SIZE)

    return output

# 5. Correctness check
with torch.inference_mode():
    pytorch_output = bn(conv_output)
    triton_output = run_triton()

    torch.cuda.synchronize()

    max_error = (pytorch_output - triton_output).abs().max().item()


print("\nCorrectness check:")
print("Maximum error:", max_error)

print("Correct:", torch.allclose(pytorch_output, triton_output, rtol=1e-4, atol=1e-5))

# 6. Benchmark helper
def benchmark(fn, name):

    # Warm-up
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()

    torch.cuda.synchronize()

    starts = []
    ends = []

    # Record GPU execution times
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
    print(f"Average: {np.mean(times):.6f} ms")
    print(f"Median:  {np.median(times):.6f} ms")
    print(f"P95:     {np.percentile(times, 95):.6f} ms")

    return np.mean(times)


# 7. Run benchmarks
print("\n========== BATCHNORM BENCHMARK ==========")

pytorch_time = benchmark(lambda: bn(conv_output), "PyTorch BatchNorm")

triton_time = benchmark(run_triton, "Triton BatchNorm")

# 8. Speedup
speedup = pytorch_time / triton_time

print("\n========== COMPARISON ==========")
print(f"PyTorch: {pytorch_time:.6f} ms")
print(f"Triton:  {triton_time:.6f} ms")
print(f"Speedup: {speedup:.3f}x")

if speedup > 1:
    print("Triton is faster!")
else:
    print("PyTorch is faster!")








