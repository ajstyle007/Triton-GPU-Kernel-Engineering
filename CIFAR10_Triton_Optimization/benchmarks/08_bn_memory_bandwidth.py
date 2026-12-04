import torch
import triton
import numpy as np
import os, sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from triton_kernels.batch_norm import batch_norm_kernel

DEVICE = "cuda"
BATCH_SIZE = 16
CHANNELS = 16
HEIGHT = 48
WIDTH = 48

BLOCK_SIZE = 4096
NUM_WARPS = 2

WARMUP = 50
ITERATIONS = 300

# 1. Create input
x = torch.randn(BATCH_SIZE, CHANNELS, HEIGHT, WIDTH, device=DEVICE)

output = torch.empty_like(x)

N_ELEMENTS = x.numel()
HW = HEIGHT * WIDTH

scale = torch.randn(CHANNELS, device=DEVICE)
shift = torch.randn(CHANNELS, device=DEVICE)

# 2. Kernel launcher
def run_triton():
    grid = (triton.cdiv(N_ELEMENTS, BLOCK_SIZE),)

    batch_norm_kernel[grid](x, scale, shift, output, N_ELEMENTS, CHANNELS, HW, BLOCK_SIZE, num_warps=NUM_WARPS)

# 3. Warmup
for _ in range(WARMUP):
    run_triton()

torch.cuda.synchronize()

# 4. Benchmark
starts = []
ends = []

for _ in range(ITERATIONS):

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    run_triton()
    end.record()

    starts.append(start)
    ends.append(end)

torch.cuda.synchronize()

times = np.array([
    s.elapsed_time(e)
    for s, e in zip(starts, ends)
])

avg_ms = np.mean(times)


# 5. Memory calculation
bytes_per_element = x.element_size()

read_bytes = N_ELEMENTS * bytes_per_element
write_bytes = N_ELEMENTS * bytes_per_element

total_bytes = read_bytes + write_bytes

# Approximate effective bandwidth
seconds = avg_ms / 1000

bandwidth_gbps = total_bytes / seconds / 1e9


# 6. Results
print("\n========== MEMORY BANDWIDTH ==========")

print("GPU:", torch.cuda.get_device_name())
print("Input shape:", tuple(x.shape))
print("Total elements:", N_ELEMENTS)
print("Data type:", x.dtype)

print(f"Read: {read_bytes / 1024**2:.2f} MB")
print(f"Write: {write_bytes / 1024**2:.2f} MB")
print(f"Total: {total_bytes / 1024**2:.2f} MB")

print(f"\nAverage latency: {avg_ms:.6f} ms")
print(f"Effective bandwidth: {bandwidth_gbps:.2f} GB/s")