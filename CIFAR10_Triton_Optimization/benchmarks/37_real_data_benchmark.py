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
ROUNDS = 5

# Load real validation dataset
dataset_path = os.path.join(BASE_DIR, "scripts", "01_dataset.py")
spec = importlib.util.spec_from_file_location("dataset", dataset_path)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)

val_loader = dataset.val_loader

checkpoint_path = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

# Load baseline
baseline = create_model(num_classes=10).to(DEVICE)
baseline.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
baseline.eval()

# Load hybrid with identical weights
hybrid = create_model(num_classes=10).to(DEVICE)
hybrid.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
hybrid.eval()

hybrid = replace_selected_layers(
    hybrid,
    batch_norm=True,
    conv2d_layers=["features.2.block.0.0"],
    depthwise_layers=["features.3.block.1.0"],
)

print("Device:", DEVICE)
print("Validation images:", len(val_loader.dataset))
print("Benchmark rounds:", ROUNDS)


def evaluate(model):
    correct = 0
    total = 0

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    accuracy = 100.0 * correct / total
    throughput = total / elapsed

    return {
        "accuracy": accuracy,
        "time": elapsed,
        "throughput": throughput,
        "total": total,
    }


# Warm-up: one complete real-data pass per model
print("\n========== WARMUP ==========")

print("Warming up baseline...")
base_warmup = evaluate(baseline)

print("Warming up hybrid...")
hybrid_warmup = evaluate(hybrid)

print("Warm-up completed.")


# Repeated full-dataset benchmark
baseline_results = []
hybrid_results = []

print("\n========== REAL DATA BENCHMARK ==========")

for round_id in range(ROUNDS):

    print(f"\nRound {round_id + 1}/{ROUNDS}")

    # Alternate execution order to reduce order bias
    if round_id % 2 == 0:
        first_model = ("Baseline", baseline, baseline_results)
        second_model = ("Hybrid", hybrid, hybrid_results)
    else:
        first_model = ("Hybrid", hybrid, hybrid_results)
        second_model = ("Baseline", baseline, baseline_results)

    for name, model, results in [first_model, second_model]:
        result = evaluate(model)
        results.append(result)

        print(
            f"{name}: "
            f"Accuracy={result['accuracy']:.2f}% | "
            f"Time={result['time']:.3f}s | "
            f"Throughput={result['throughput']:.2f} img/s"
        )


# Summarize results
def summarize(name, results):
    times = np.array([r["time"] for r in results])
    accuracies = np.array([r["accuracy"] for r in results])
    throughputs = np.array([r["throughput"] for r in results])

    print(f"\n{name}")
    print(f"Accuracy:       {np.mean(accuracies):.2f}%")
    print(f"Mean time:      {np.mean(times):.4f} sec")
    print(f"Median time:    {np.median(times):.4f} sec")
    print(f"Min time:       {np.min(times):.4f} sec")
    print(f"Max time:       {np.max(times):.4f} sec")
    print(f"Mean throughput: {np.mean(throughputs):.2f} images/sec")

    return np.median(times)


print("\n========== FINAL RESULTS ==========")

baseline_median = summarize("PYTORCH BASELINE", baseline_results)
hybrid_median = summarize("TRITON HYBRID", hybrid_results)

speedup = baseline_median / hybrid_median

print("\n========== SPEED COMPARISON ==========")
print(f"Baseline median: {baseline_median:.4f} sec")
print(f"Hybrid median:   {hybrid_median:.4f} sec")
print(f"Speedup:         {speedup:.4f}x")

if speedup > 1:
    print("Hybrid is faster.")
else:
    print("PyTorch baseline is faster.")

print("\nBenchmark completed.")



# Dataset preparation complete!
# Classes: ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
# Training samples: 40000
# Validation samples: 10000
# Image batch shape: torch.Size([16, 3, 96, 96])
# Labels shape: torch.Size([16])
# Image dtype: torch.float32
# Image device: cpu
# GPU available: True
# Device: cuda
# Validation images: 10000
# Benchmark rounds: 5

# ========== WARMUP ==========
# Warming up baseline...
# Warming up hybrid...
# Warm-up completed.

# ========== REAL DATA BENCHMARK ==========

# Round 1/5
# Baseline: Accuracy=69.94% | Time=7.043s | Throughput=1419.84 img/s
# Hybrid: Accuracy=69.95% | Time=7.399s | Throughput=1351.46 img/s

# Round 2/5
# Hybrid: Accuracy=69.95% | Time=7.299s | Throughput=1370.02 img/s
# Baseline: Accuracy=69.94% | Time=7.046s | Throughput=1419.20 img/s

# Round 3/5
# Baseline: Accuracy=69.94% | Time=6.951s | Throughput=1438.55 img/s
# Hybrid: Accuracy=69.95% | Time=7.442s | Throughput=1343.70 img/s

# Round 4/5
# Hybrid: Accuracy=69.95% | Time=7.414s | Throughput=1348.82 img/s
# Baseline: Accuracy=69.94% | Time=7.073s | Throughput=1413.85 img/s

# Round 5/5
# Baseline: Accuracy=69.94% | Time=7.015s | Throughput=1425.53 img/s
# Hybrid: Accuracy=69.95% | Time=7.382s | Throughput=1354.59 img/s

# ========== FINAL RESULTS ==========

# PYTORCH BASELINE
# Accuracy:       69.94%
# Mean time:      7.0257 sec
# Median time:    7.0430 sec
# Min time:       6.9514 sec
# Max time:       7.0729 sec
# Mean throughput: 1423.40 images/sec

# TRITON HYBRID
# Accuracy:       69.95%
# Mean time:      7.3874 sec
# Median time:    7.3994 sec
# Min time:       7.2992 sec
# Max time:       7.4422 sec
# Mean throughput: 1353.72 images/sec

# ========== SPEED COMPARISON ==========
# Baseline median: 7.0430 sec
# Hybrid median:   7.3994 sec
# Speedup:         0.9518x
# PyTorch baseline is faster.

# Benchmark completed.