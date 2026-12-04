import os
import sys
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from models.model import create_model
from triton_kernels.hybrid_model import replace_selected_layers

# Configuration
DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 50
ITERATIONS = 300

checkpoint_path = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

# Load identical models
baseline = create_model(num_classes=10).to(DEVICE)
baseline.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
baseline.eval()

hybrid = create_model(num_classes=10).to(DEVICE)
hybrid.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
hybrid.eval()

hybrid = replace_selected_layers(hybrid,
    batch_norm=True,
    conv2d_layers=["features.2.block.0.0"],
    depthwise_layers=["features.3.block.1.0"],
)

# Fixed input
x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)

def run_baseline():
    with torch.inference_mode():
        return baseline(x)

def run_hybrid():
    with torch.inference_mode():
        return hybrid(x)

# Compile/warm up Triton and PyTorch
print("Warming up both models...")

with torch.inference_mode():
    for _ in range(WARMUP):
        run_baseline()
        run_hybrid()

torch.cuda.synchronize()

# Paired alternating benchmark
baseline_times = []
hybrid_times = []

print("Running paired benchmark...")

for i in range(ITERATIONS):
    if i % 2 == 0:
        functions = [
            ("baseline", run_baseline),
            ("hybrid", run_hybrid),
        ]
    else:
        functions = [
            ("hybrid", run_hybrid),
            ("baseline", run_baseline),
        ]

    events = {}

    with torch.inference_mode():
        for name, fn in functions:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            fn()
            end.record()

            events[name] = (start, end)

    torch.cuda.synchronize()

    for name, (start, end) in events.items():
        elapsed = start.elapsed_time(end)

        if name == "baseline":
            baseline_times.append(elapsed)
        else:
            hybrid_times.append(elapsed)

baseline_times = np.array(baseline_times)
hybrid_times = np.array(hybrid_times)

# Results
def report(name, times):
    print(f"\n{name}")
    print(f"Average: {np.mean(times):.6f} ms")
    print(f"Median:  {np.median(times):.6f} ms")
    print(f"P95:     {np.percentile(times, 95):.6f} ms")

print("\n========== FULL MODEL BENCHMARK ==========")

report("PyTorch Baseline", baseline_times)
report("Triton Hybrid", hybrid_times)

baseline_median = np.median(baseline_times)
hybrid_median = np.median(hybrid_times)

speedup = baseline_median / hybrid_median

print("\n========== COMPARISON ==========")
print(f"Baseline median: {baseline_median:.6f} ms")
print(f"Hybrid median:   {hybrid_median:.6f} ms")
print(f"Speedup:         {speedup:.4f}x")

if speedup > 1:
    print("Hybrid model is faster!")
else:
    print("PyTorch baseline is faster.")

print("\nBenchmark completed.")
