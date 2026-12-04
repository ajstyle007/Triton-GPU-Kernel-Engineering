import os
import sys
import torch
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.conv2d_fp32_tiled import triton_conv2d_fp32_tiled

DEVICE = "cuda"
WARMUP = 30
ITERATIONS = 150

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
    16, 3, 96, 96,
    device=DEVICE,
    dtype=torch.float32
).contiguous()

weight = conv.weight.detach().contiguous()

stride = conv.stride[0]
padding = conv.padding[0]

configs = [
    (16, 8, 4),
    (16, 16, 4),
    (32, 8, 4),
    (32, 16, 4),
    (64, 8, 4),
    (64, 16, 4),
    (128, 8, 4),
    (128, 16, 4),
    (32, 16, 8),
    (64, 16, 8),
]

def run_config(bm, bn, warps):
    return triton_conv2d_fp32_tiled(
        x,
        weight,
        stride=stride,
        padding=padding,
        BLOCK_M=bm,
        BLOCK_N=bn,
        num_warps=warps
    )

def benchmark(fn):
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

    return np.median(times), np.mean(times), np.percentile(times, 95)


results = []

print("GPU:", torch.cuda.get_device_name())
print("\n========== TILE CONFIGURATION TUNING ==========")

for bm, bn, warps in configs:
    try:
        fn = lambda: run_config(bm, bn, warps)

        output = fn()
        reference = conv(x)

        error = (reference - output).abs().max().item()

        if not torch.allclose(
            reference, output, rtol=1e-4, atol=1e-5
        ):
            print(
                f"FAILED BM={bm}, BN={bn}, WARPS={warps}, "
                f"error={error:.8f}"
            )
            continue

        median, avg, p95 = benchmark(fn)

        results.append({
            "BM": bm,
            "BN": bn,
            "WARPS": warps,
            "median": median,
            "average": avg,
            "p95": p95,
            "max_error": error
        })

        print(
            f"BM={bm:3}, BN={bn:2}, WARPS={warps} | "
            f"Median={median:.6f} ms | "
            f"Avg={avg:.6f} ms | "
            f"P95={p95:.6f} ms"
        )

    except Exception as e:
        print(f"FAILED BM={bm}, BN={bn}, WARPS={warps}: {e}")


results.sort(key=lambda item: item["median"])

print("\n========== FINAL RANKING ==========")

for rank, result in enumerate(results, 1):
    print(rank, result)

if results:
    print("\nBEST CONFIGURATION:")
    print(results[0])
