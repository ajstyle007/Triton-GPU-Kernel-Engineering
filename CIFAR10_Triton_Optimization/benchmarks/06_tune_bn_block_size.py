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

BLOCK_SIZES = [256, 512, 1024, 2048, 4096]

# 1. Load model
model = create_model(num_classes=10).to(DEVICE)

checkpoint = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))

model.eval()

conv = model.features[0][0]
bn = model.features[0][1]

print("GPU:", torch.cuda.get_device_name())


# 2. Prepare input
with torch.inference_mode():
    x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)
    conv_output = conv(x)

N, C, H, W = conv_output.shape
N_ELEMENTS = conv_output.numel()


# 3. Precompute BN parameters
scale = bn.weight.detach() * torch.rsqrt(bn.running_var.detach() + bn.eps)

shift = bn.bias.detach() - bn.running_mean.detach() * scale

# 4. PyTorch reference
with torch.inference_mode():
    pytorch_output = bn(conv_output)

# 5. Benchmark function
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

    times = np.array([
        start.elapsed_time(end)
        for start, end in zip(starts, ends)
    ])

    return np.mean(times), np.median(times), np.percentile(times, 95)


# 6. Test different block sizes
results = []

print("\n========== BLOCK SIZE TUNING ==========")

for BLOCK_SIZE in BLOCK_SIZES:

    output = torch.empty_like(conv_output)

    grid = (triton.cdiv(N_ELEMENTS, BLOCK_SIZE),)


    def run_triton():
        batch_norm_kernel[grid](conv_output, scale, shift, output, N_ELEMENTS, C, H * W, BLOCK_SIZE)

         # Correctness
    with torch.inference_mode():
        run_triton()
        torch.cuda.synchronize()

        max_error = (pytorch_output - output).abs().max().item()

        correct = torch.allclose(pytorch_output, output, rtol=1e-4, atol=1e-5)

    # Performance
    avg, median, p95 = benchmark(run_triton)

    results.append({
        "block_size": BLOCK_SIZE,
        "avg": avg,
        "median": median,
        "p95": p95,
        "max_error": max_error,
        "correct": correct
    })

    print(
        f"BLOCK={BLOCK_SIZE:4d} | "
        f"AVG={avg:.6f} ms | "
        f"MEDIAN={median:.6f} ms | "
        f"P95={p95:.6f} ms | "
        f"ERROR={max_error:.8f} | "
        f"CORRECT={correct}"
    )


# 7. Best configuration
valid_results = [r for r in results if r["correct"]]

print("\n========== BEST CONFIGURATION ==========")

if valid_results:
    best = min(valid_results, key=lambda r: r["avg"])

    print("Best block size:", best["block_size"])
    print(f"Average latency: {best['avg']:.6f} ms")
    print(f"Median latency:  {best['median']:.6f} ms")
    print(f"P95 latency:     {best['p95']:.6f} ms")
else:
    print("No configuration passed correctness.")
