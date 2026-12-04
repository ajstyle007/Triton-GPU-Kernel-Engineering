import os
import sys
import time
import copy
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.batch_norm_module import replace_batchnorm_with_triton

# Load validation dataset
import importlib.util

dataset_path = os.path.join(BASE_DIR, "scripts", "01_dataset.py")
spec = importlib.util.spec_from_file_location("dataset", dataset_path)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)

val_loader = dataset.val_loader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WARMUP = 50
ITERATIONS = 300

print("Device:", DEVICE)
print("GPU:", torch.cuda.get_device_name() if DEVICE.type == "cuda" else "CPU")

# Load checkpoint
checkpoint_path = os.path.join(
    BASE_DIR, "models", "mobilenet_cifar10.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

# Load baseline
baseline = create_model(num_classes=10).to(DEVICE)
baseline.load_state_dict(checkpoint)
baseline.eval()

# Create Triton hybrid
hybrid = copy.deepcopy(baseline)
replace_batchnorm_with_triton(hybrid)
hybrid.eval()

bn_count = sum(
    1 for module in hybrid.modules()
    if module.__class__.__name__ == "TritonBatchNorm2d"
)

print("Triton BN modules:", bn_count)

# Collect representative validation batches
benchmark_batches = []

for images, _ in val_loader:
    benchmark_batches.append(images.to(DEVICE))

    if len(benchmark_batches) >= 20:
        break

print("Benchmark batches:", len(benchmark_batches))


def benchmark_model(model, name):
    model.eval()

    # Warmup
    with torch.inference_mode():
        for i in range(WARMUP):
            images = benchmark_batches[i % len(benchmark_batches)]
            model(images)

    torch.cuda.synchronize()

    # CUDA event benchmark
    times = []

    with torch.inference_mode():
        for i in range(ITERATIONS):
            images = benchmark_batches[i % len(benchmark_batches)]

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            model(images)
            end.record()

            times.append((start, end))

    torch.cuda.synchronize()

    latency = np.array([
        start.elapsed_time(end)
        for start, end in times
    ])

    avg_latency = np.mean(latency)
    median_latency = np.median(latency)
    p95_latency = np.percentile(latency, 95)

    throughput = (
        benchmark_batches[0].shape[0] * 1000 / avg_latency
    )

    print(f"\n========== {name} ==========")
    print(f"Average latency: {avg_latency:.6f} ms")
    print(f"Median latency:  {median_latency:.6f} ms")
    print(f"P95 latency:     {p95_latency:.6f} ms")
    print(f"Throughput:      {throughput:.2f} images/sec")

    return {
        "average": avg_latency,
        "median": median_latency,
        "p95": p95_latency,
        "throughput": throughput
    }


# Reset peak memory before each model measurement
torch.cuda.reset_peak_memory_stats()

baseline_results = benchmark_model(
    baseline,
    "PYTORCH BASELINE"
)

baseline_memory = (
    torch.cuda.max_memory_allocated() / (1024 ** 2)
)

torch.cuda.reset_peak_memory_stats()

hybrid_results = benchmark_model(
    hybrid,
    "TRITON HYBRID - ALL BN"
)

hybrid_memory = (
    torch.cuda.max_memory_allocated() / (1024 ** 2)
)

# Final comparison
speedup = (
    baseline_results["average"] /
    hybrid_results["average"]
)

print("\n========== FINAL COMPARISON ==========")
print(f"PyTorch average: {baseline_results['average']:.6f} ms")
print(f"Triton average:  {hybrid_results['average']:.6f} ms")

print(f"PyTorch throughput: {baseline_results['throughput']:.2f} images/sec")
print(f"Triton throughput:  {hybrid_results['throughput']:.2f} images/sec")

print(f"PyTorch peak memory: {baseline_memory:.2f} MB")
print(f"Triton peak memory:  {hybrid_memory:.2f} MB")

print(f"\nSpeedup: {speedup:.3f}x")

if speedup > 1:
    print("Triton hybrid is faster!")
else:
    print("PyTorch baseline is faster.")
