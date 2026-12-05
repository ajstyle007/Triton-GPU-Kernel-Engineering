import torch
import torch.nn.functional as F
import numpy as np

DEVICE = "cuda"

B, H, N, D = 1, 1, 128, 64

WARMUP = 50
ITERATIONS = 300

q = torch.randn(B, H, N, D, device=DEVICE)
k = torch.randn_like(q)
v = torch.randn_like(q)

def run_sdpa():
    return F.scaled_dot_product_attention(
        q, k, v,
        is_causal=True
    )

# Warmup
for _ in range(WARMUP):
    output = run_sdpa()


torch.cuda.synchronize()

# Benchmark using CUDA events
starts = []
ends = []

for _ in range(ITERATIONS):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    output = run_sdpa()
    end.record()

    starts.append(start)
    ends.append(end)

torch.cuda.synchronize()

times = np.array([
    start.elapsed_time(end)
    for start, end in zip(starts, ends)
])

print("\n========== PYTORCH SDPA BENCHMARK ==========")
print("Sequence length:", N)
print("Head dimension:", D)
print(f"Average: {times.mean():.6f} ms")
print(f"Median:  {np.median(times):.6f} ms")
print(f"P95:     {np.percentile(times, 95):.6f} ms")

print("\nOutput shape:", output.shape)


# PyTorch SDPA baseline is:

# ========== PYTORCH SDPA BENCHMARK ==========
# Sequence length: 128
# Head dimension: 64
# Average: 0.094915 ms
# Median:  0.080896 ms
# P95:     0.178282 ms

# Output shape: torch.Size([1, 1, 128, 64])