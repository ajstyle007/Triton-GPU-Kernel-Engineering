import os
import sys
import time
import numpy as np
import torch
import importlib.util

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from models.model import create_model
from triton_kernels.hybrid_model import replace_selected_layers

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
ROUNDS = 5

# Load validation dataset
dataset_path = os.path.join(BASE_DIR, "scripts", "01_dataset.py")
spec = importlib.util.spec_from_file_location("dataset", dataset_path)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)

val_loader = dataset.val_loader

# Collect real validation data on CPU first
print("\nCollecting validation data...")

images_list = []
labels_list = []

for images, labels in val_loader:
    images_list.append(images)
    labels_list.append(labels)

# Transfer complete dataset to GPU
all_images = torch.cat(images_list, dim=0).to(DEVICE)
all_labels = torch.cat(labels_list, dim=0).to(DEVICE)

del images_list, labels_list

torch.cuda.synchronize()

TOTAL_IMAGES = all_images.shape[0]

print("GPU:", torch.cuda.get_device_name())
print("Validation images:", TOTAL_IMAGES)
print("GPU input shape:", all_images.shape)
print(
    "Input memory:",
    round(all_images.numel() * all_images.element_size() / (1024**3), 3),
    "GB"
)

# Load baseline
checkpoint_path = os.path.join(
    BASE_DIR, "models", "mobilenet_cifar10.pth"
)

baseline = create_model(num_classes=10).to(DEVICE)
baseline.load_state_dict(
    torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
)
baseline.eval()

# Load hybrid
hybrid = create_model(num_classes=10).to(DEVICE)
hybrid.load_state_dict(
    torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
)
hybrid.eval()

hybrid = replace_selected_layers(
    hybrid,
    batch_norm=True,
    conv2d_layers=["features.2.block.0.0"],
    depthwise_layers=["features.3.block.1.0"],
)

print("\nBoth models loaded successfully.")

def evaluate(model):
    correct = 0
    total = 0

    torch.cuda.synchronize()
    wall_start = time.perf_counter()

    gpu_start = torch.cuda.Event(enable_timing=True)
    gpu_end = torch.cuda.Event(enable_timing=True)

    gpu_start.record()

    with torch.inference_mode():
        for start in range(0, TOTAL_IMAGES, BATCH_SIZE):
            end = min(start + BATCH_SIZE, TOTAL_IMAGES)

            images = all_images[start:end]
            labels = all_labels[start:end]

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    gpu_end.record()
    torch.cuda.synchronize()

    wall_time = time.perf_counter() - wall_start
    gpu_time = gpu_start.elapsed_time(gpu_end) / 1000.0

    return {
        "accuracy": 100.0 * correct / total,
        "gpu_time": gpu_time,
        "wall_time": wall_time,
        "throughput": total / gpu_time,
    }


# One full warm-up pass per model
print("\n========== WARMUP ==========")

print("Baseline warm-up...")
evaluate(baseline)

print("Hybrid warm-up...")
evaluate(hybrid)

print("Warm-up completed.")

# Benchmark
baseline_results = []
hybrid_results = []

print("\n========== GPU RESIDENT BENCHMARK ==========")

for round_id in range(ROUNDS):

    print(f"\nRound {round_id + 1}/{ROUNDS}")

    if round_id % 2 == 0:
        execution_order = [
            ("Baseline", baseline, baseline_results),
            ("Hybrid", hybrid, hybrid_results),
        ]
    else:
        execution_order = [
            ("Hybrid", hybrid, hybrid_results),
            ("Baseline", baseline, baseline_results),
        ]

    for name, model, results in execution_order:
        result = evaluate(model)
        results.append(result)

        print(
            f"{name}: "
            f"Accuracy={result['accuracy']:.2f}% | "
            f"GPU={result['gpu_time']:.4f}s | "
            f"Wall={result['wall_time']:.4f}s | "
            f"Throughput={result['throughput']:.2f} img/s"
        )


# Final report
def summarize(name, results):
    gpu_times = np.array([r["gpu_time"] for r in results])
    wall_times = np.array([r["wall_time"] for r in results])
    accuracies = np.array([r["accuracy"] for r in results])
    throughputs = np.array([r["throughput"] for r in results])

    print(f"\n{name}")
    print(f"Accuracy:           {np.mean(accuracies):.2f}%")
    print(f"Median GPU time:    {np.median(gpu_times):.4f}s")
    print(f"Mean GPU time:      {np.mean(gpu_times):.4f}s")
    print(f"Median wall time:   {np.median(wall_times):.4f}s")
    print(f"Mean throughput:    {np.mean(throughputs):.2f} img/s")

    return np.median(gpu_times)

print("\n========== FINAL COMPARISON ==========")

baseline_time = summarize("PYTORCH BASELINE", baseline_results)
hybrid_time = summarize("TRITON HYBRID", hybrid_results)

speedup = baseline_time / hybrid_time

print("\n========== GPU SPEEDUP ==========")
print(f"Baseline: {baseline_time:.4f}s")
print(f"Hybrid:   {hybrid_time:.4f}s")
print(f"Speedup:  {speedup:.4f}x")

if speedup > 1:
    print("Hybrid GPU execution is faster.")
else:
    print("PyTorch GPU execution is faster.")

print("\nBenchmark completed.")
