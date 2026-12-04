import torch
import torch.nn.functional as F
import os, sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from triton_kernels.depthwise_conv2d import triton_depthwise_conv2d
from triton_kernels.depthwise_conv2d_tiled import triton_depthwise_conv2d_tiled

# Input
N, C, H, W = 16, 16, 64, 64

# Depthwise convolution parameters
K = 3
STRIDE = 1
PADDING = 1

x = torch.randn(N, C, H, W, device="cuda", dtype=torch.float32)

# One 3x3 filter per channel
weight = torch.randn(C, 1, K, K, device="cuda", dtype=torch.float32)

# PyTorch reference
reference = F.conv2d(x, weight, stride=STRIDE, padding=PADDING, groups=C)

print("Input shape:", x.shape)
print("Weight shape:", weight.shape)
print("Output shape:", reference.shape)
print("Output dtype:", reference.dtype)


triton_output = triton_depthwise_conv2d(x, weight, stride=STRIDE, padding=PADDING)

error = (reference - triton_output).abs()

print("\n===== TRITON CORRECTNESS =====")
print("Triton output shape:", triton_output.shape)
print("Max absolute error:", error.max().item())
print("Mean absolute error:", error.mean().item())
print("Allclose:", torch.allclose(reference, triton_output, atol=1e-4, rtol=1e-4))


def benchmark(fn, warmup=50, iterations=200):
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(iterations):
        fn()

    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iterations


# Benchmark both implementations
pytorch_latency = benchmark(lambda: F.conv2d(x, weight, stride=STRIDE, padding=PADDING, groups=C))

triton_latency = benchmark(lambda: triton_depthwise_conv2d(x, weight, stride=STRIDE, padding=PADDING))

print("\n===== PERFORMANCE BENCHMARK =====")
print(f"PyTorch: {pytorch_latency:.5f} ms")
print(f"Triton:  {triton_latency:.5f} ms")
print(f"Speedup: {pytorch_latency / triton_latency:.3f}x")



print("\n===== BLOCK SIZE TUNING =====")

configs = [128, 256, 512, 1024]

results = []

for block_size in configs:

    latency = benchmark(lambda: triton_depthwise_conv2d(x, weight, stride=STRIDE, padding=PADDING, BLOCK_SIZE=block_size))

    results.append((block_size, latency))

    print(f"BLOCK_SIZE={block_size:4d} | " f"Latency={latency:.5f} ms")

best = min(results, key=lambda item: item[1])

print("\nBEST CONFIGURATION:")
print(f"BLOCK_SIZE={best[0]}, Latency={best[1]:.5f} ms")


print("\n===== NUM_WARPS TUNING =====")

warp_configs = [1, 2, 4, 8]

warp_results = []

for warps in warp_configs:

    latency = benchmark(
        lambda: triton_depthwise_conv2d(x, weight, stride=STRIDE, padding=PADDING, BLOCK_SIZE=128, num_warps=warps))

    warp_results.append((warps, latency))

    print(f"NUM_WARPS={warps:2d} | " f"Latency={latency:.5f} ms")

best_warp = min(warp_results, key=lambda item: item[1])

print("\nBEST WARP CONFIGURATION:")
print(f"NUM_WARPS={best_warp[0]}, Latency={best_warp[1]:.5f} ms")


# Input shape: torch.Size([16, 16, 64, 64])
# Weight shape: torch.Size([16, 1, 3, 3])
# Output shape: torch.Size([16, 16, 64, 64])
# Output dtype: torch.float32

# ===== TRITON CORRECTNESS =====
# Triton output shape: torch.Size([16, 16, 64, 64])
# Max absolute error: 0.0
# Mean absolute error: 0.0
# Allclose: True

# ===== PERFORMANCE BENCHMARK =====
# PyTorch: 0.12339 ms
# Triton:  0.08388 ms
# Speedup: 1.471x

# ===== BLOCK SIZE TUNING =====
# BLOCK_SIZE= 128 | Latency=0.08298 ms
# BLOCK_SIZE= 256 | Latency=0.08374 ms
# BLOCK_SIZE= 512 | Latency=0.08485 ms
# BLOCK_SIZE=1024 | Latency=0.08780 ms

# BEST CONFIGURATION:
# BLOCK_SIZE=128, Latency=0.08298 ms

# ===== NUM_WARPS TUNING =====
# NUM_WARPS= 1 | Latency=0.08291 ms
# NUM_WARPS= 2 | Latency=0.08322 ms
# NUM_WARPS= 4 | Latency=0.08257 ms
# NUM_WARPS= 8 | Latency=0.09988 ms

# BEST WARP CONFIGURATION:
# NUM_WARPS=4, Latency=0.08257 ms



# Tiled implementation
tiled_output = triton_depthwise_conv2d_tiled(x, weight, padding=PADDING, BLOCK_SIZE=128)

tiled_error = (reference - tiled_output).abs()

print("\n===== TILED KERNEL CORRECTNESS =====")
print("Output shape:", tiled_output.shape)
print("Max error:", tiled_error.max().item())
print("Mean error:", tiled_error.mean().item())

print("Allclose:", torch.allclose(reference, tiled_output, atol=1e-4, rtol=1e-4))


print("\n===== DIRECT vs TILED PERFORMANCE =====")

# Warmup
for _ in range(50):
    triton_depthwise_conv2d(x, weight, padding=PADDING, BLOCK_SIZE=128)
    triton_depthwise_conv2d_tiled(x, weight, padding=PADDING, BLOCK_SIZE=128)

torch.cuda.synchronize()

# Benchmark
direct_ms = benchmark(lambda: triton_depthwise_conv2d(x, weight, padding=PADDING, BLOCK_SIZE=128))

tiled_ms = benchmark(lambda: triton_depthwise_conv2d_tiled(x, weight, padding=PADDING, BLOCK_SIZE=128))

print(f"Direct Triton: {direct_ms:.5f} ms")
print(f"Tiled Triton:  {tiled_ms:.5f} ms")
print(f"Speedup:       {direct_ms / tiled_ms:.3f}x")