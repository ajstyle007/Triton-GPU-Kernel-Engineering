import os
import sys
import torch
import torch.nn.functional as F
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.conv2d_module import replace_conv2d_with_triton

WARMUP = 100
ITERATIONS = 200
ROUNDS = 5

device = "cuda"

baseline = create_model(num_classes=10).to(device).eval()

hybrid = create_model(num_classes=10).to(device).eval()
hybrid.load_state_dict(baseline.state_dict())

replace_conv2d_with_triton(
    hybrid,
    "features.2.block.0.0"
)

x = torch.randn(16, 3, 96, 96, device=device)

def run(model):
    with torch.inference_mode():
        return model(x)

def benchmark(model):
    for _ in range(WARMUP):
        run(model)

    torch.cuda.synchronize()

    times = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(ITERATIONS):
        start.record()
        run(model)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))

    return np.array(times)

# Correctness
with torch.inference_mode():
    a = run(baseline)
    b = run(hybrid)

torch.cuda.synchronize()

print("Maximum error:", (a - b).abs().max().item())
print("Allclose:", torch.allclose(a, b, rtol=1e-4, atol=1e-5))

results = {"PyTorch": [], "Hybrid": []}

for r in range(ROUNDS):
    print(f"\nRound {r + 1}")

    if r % 2 == 0:
        order = [("PyTorch", baseline), ("Hybrid", hybrid)]
    else:
        order = [("Hybrid", hybrid), ("PyTorch", baseline)]

    for name, model in order:
        times = benchmark(model)
        results[name].extend(times)

        print(
            f"{name}: median={np.median(times):.6f} ms"
        )

for name in results:
    values = np.array(results[name])
    print(f"\n{name} pooled median: {np.median(values):.6f} ms")
    print(f"{name} pooled P95: {np.percentile(values, 95):.6f} ms")

speedup = (
    np.median(results["PyTorch"]) /
    np.median(results["Hybrid"])
)

print(f"\nOverall speedup: {speedup:.3f}x")
