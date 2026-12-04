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

DEVICE = torch.device("cuda")
BATCH_SIZE = 16
ROUNDS = 15
WARMUP_ROUNDS = 1

# Load real validation dataset
dataset_path = os.path.join(BASE_DIR, "scripts", "01_dataset.py")
spec = importlib.util.spec_from_file_location("dataset", dataset_path)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)

val_loader = dataset.val_loader

print("Collecting real validation data...")

images = []
labels = []

for x, y in val_loader:
    images.append(x)
    labels.append(y)

all_images = torch.cat(images).to(DEVICE)
all_labels = torch.cat(labels).to(DEVICE)

del images, labels

TOTAL = all_images.shape[0]

print("GPU:", torch.cuda.get_device_name())
print("Validation images:", TOTAL)
print("Input shape:", all_images.shape)

# Load models
checkpoint = os.path.join(
    BASE_DIR, "models", "mobilenet_cifar10.pth"
)

baseline = create_model(num_classes=10).to(DEVICE)
baseline.load_state_dict(
    torch.load(checkpoint, map_location=DEVICE, weights_only=True)
)
baseline.eval()

hybrid = create_model(num_classes=10).to(DEVICE)
hybrid.load_state_dict(
    torch.load(checkpoint, map_location=DEVICE, weights_only=True)
)
hybrid.eval()

hybrid = replace_selected_layers(
    hybrid,
    batch_norm=True,
    conv2d_layers=["features.2.block.0.0"],
    depthwise_layers=["features.3.block.1.0"],
)

def evaluate(model):
    correct = torch.zeros((), device=DEVICE, dtype=torch.int64)

    torch.cuda.synchronize()
    wall_start = time.perf_counter()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()

    with torch.inference_mode():
        for start in range(0, TOTAL, BATCH_SIZE):
            end = min(start + BATCH_SIZE, TOTAL)

            x = all_images[start:end]
            y = all_labels[start:end]

            output = model(x)
            predictions = output.argmax(dim=1)

            correct += (predictions == y).sum()

    end_event.record()
    torch.cuda.synchronize()

    wall_time = time.perf_counter() - wall_start
    gpu_time = start_event.elapsed_time(end_event) / 1000

    accuracy = 100 * correct.item() / TOTAL

    return {
        "accuracy": accuracy,
        "gpu_time": gpu_time,
        "wall_time": wall_time,
        "throughput": TOTAL / gpu_time,
    }


# Warm-up
print("\n========== WARMUP ==========")

for i in range(WARMUP_ROUNDS):
    print(f"Warm-up pass {i + 1}")
    evaluate(baseline)
    evaluate(hybrid)

baseline_results = []
hybrid_results = []

# Alternating paired benchmark
print("\n========== FINAL 15-ROUND BENCHMARK ==========")

for i in range(ROUNDS):

    if i % 2 == 0:
        order = [
            ("Baseline", baseline, baseline_results),
            ("Hybrid", hybrid, hybrid_results),
        ]
    else:
        order = [
            ("Hybrid", hybrid, hybrid_results),
            ("Baseline", baseline, baseline_results),
        ]

    print(f"\nRound {i + 1}/{ROUNDS}")

    for name, model, results in order:
        result = evaluate(model)
        results.append(result)

        print(
            f"{name}: "
            f"Accuracy={result['accuracy']:.2f}% | "
            f"GPU={result['gpu_time']:.4f}s | "
            f"Wall={result['wall_time']:.4f}s | "
            f"Throughput={result['throughput']:.2f}"
        )


# Final statistics
def summarize(name, results):
    gpu = np.array([r["gpu_time"] for r in results])
    wall = np.array([r["wall_time"] for r in results])
    accuracy = np.array([r["accuracy"] for r in results])

    print(f"\n{name}")
    print(f"Accuracy:      {np.mean(accuracy):.2f}%")
    print(f"GPU median:    {np.median(gpu):.4f}s")
    print(f"GPU mean:      {np.mean(gpu):.4f}s")
    print(f"GPU P95:       {np.percentile(gpu, 95):.4f}s")
    print(f"Wall median:   {np.median(wall):.4f}s")
    print(f"GPU min/max:   {np.min(gpu):.4f}/{np.max(gpu):.4f}s")

    return gpu


print("\n========== FINAL RESULTS ==========")

base_gpu = summarize("PYTORCH BASELINE", baseline_results)
hybrid_gpu = summarize("TRITON HYBRID", hybrid_results)

paired_ratios = base_gpu / hybrid_gpu

print("\n========== FINAL COMPARISON ==========")
print(f"Baseline median: {np.median(base_gpu):.4f}s")
print(f"Hybrid median:   {np.median(hybrid_gpu):.4f}s")
print(f"Median paired speedup: {np.median(paired_ratios):.4f}x")
print(f"Mean paired speedup:   {np.mean(paired_ratios):.4f}x")

if np.median(paired_ratios) > 1:
    print("Hybrid is faster by paired median.")
else:
    print("Baseline is faster by paired median.")

print("\nFinal benchmark completed.")



# Dataset preparation complete!
# Classes: ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
# Training samples: 40000
# Validation samples: 10000
# Image batch shape: torch.Size([16, 3, 96, 96])
# Labels shape: torch.Size([16])
# Image dtype: torch.float32
# Image device: cpu
# GPU available: True
# Collecting real validation data...
# GPU: NVIDIA GeForce RTX 2050
# Validation images: 10000
# Input shape: torch.Size([10000, 3, 96, 96])

# ========== WARMUP ==========
# Warm-up pass 1

# ========== FINAL 15-ROUND BENCHMARK ==========

# Round 1/15
# Baseline: Accuracy=69.94% | GPU=3.0754s | Wall=3.0755s | Throughput=3251.56
# Hybrid: Accuracy=69.95% | GPU=3.4187s | Wall=3.4188s | Throughput=2925.10

# Round 2/15
# Hybrid: Accuracy=69.95% | GPU=3.4271s | Wall=3.4272s | Throughput=2917.91
# Baseline: Accuracy=69.94% | GPU=3.1619s | Wall=3.1620s | Throughput=3162.62

# Round 3/15
# Baseline: Accuracy=69.94% | GPU=3.8163s | Wall=3.8164s | Throughput=2620.35
# Hybrid: Accuracy=69.95% | GPU=3.4218s | Wall=3.4219s | Throughput=2922.43

# Round 4/15
# Hybrid: Accuracy=69.95% | GPU=4.0692s | Wall=4.0693s | Throughput=2457.46
# Baseline: Accuracy=69.94% | GPU=3.0587s | Wall=3.0588s | Throughput=3269.33

# Round 5/15
# Baseline: Accuracy=69.94% | GPU=4.2213s | Wall=4.2214s | Throughput=2368.92
# Hybrid: Accuracy=69.95% | GPU=3.4041s | Wall=3.4042s | Throughput=2937.67

# Round 6/15
# Hybrid: Accuracy=69.95% | GPU=3.7071s | Wall=3.7072s | Throughput=2697.50
# Baseline: Accuracy=69.94% | GPU=3.2031s | Wall=3.2032s | Throughput=3121.99

# Round 7/15
# Baseline: Accuracy=69.94% | GPU=3.1006s | Wall=3.1007s | Throughput=3225.14
# Hybrid: Accuracy=69.95% | GPU=3.3938s | Wall=3.3939s | Throughput=2946.55

# Round 8/15
# Hybrid: Accuracy=69.95% | GPU=3.5604s | Wall=3.5605s | Throughput=2808.65
# Baseline: Accuracy=69.94% | GPU=3.0654s | Wall=3.0655s | Throughput=3262.20

# Round 9/15
# Baseline: Accuracy=69.94% | GPU=3.0569s | Wall=3.0569s | Throughput=3271.32
# Hybrid: Accuracy=69.95% | GPU=4.5694s | Wall=4.5695s | Throughput=2188.45

# Round 10/15
# Hybrid: Accuracy=69.95% | GPU=3.3802s | Wall=3.3803s | Throughput=2958.41
# Baseline: Accuracy=69.94% | GPU=3.0688s | Wall=3.0689s | Throughput=3258.61

# Round 11/15
# Baseline: Accuracy=69.94% | GPU=3.2611s | Wall=3.2612s | Throughput=3066.40
# Hybrid: Accuracy=69.95% | GPU=4.7368s | Wall=4.7369s | Throughput=2111.14

# Round 12/15
# Hybrid: Accuracy=69.95% | GPU=3.3809s | Wall=3.3810s | Throughput=2957.76
# Baseline: Accuracy=69.94% | GPU=3.1134s | Wall=3.1135s | Throughput=3211.88

# Round 13/15
# Baseline: Accuracy=69.94% | GPU=3.3918s | Wall=3.3918s | Throughput=2948.33
# Hybrid: Accuracy=69.95% | GPU=3.9928s | Wall=3.9928s | Throughput=2504.54

# Round 14/15
# Hybrid: Accuracy=69.95% | GPU=3.4026s | Wall=3.4027s | Throughput=2938.90
# Baseline: Accuracy=69.94% | GPU=3.0770s | Wall=3.0770s | Throughput=3249.95

# Round 15/15
# Baseline: Accuracy=69.94% | GPU=3.2311s | Wall=3.2312s | Throughput=3094.91
# Hybrid: Accuracy=69.95% | GPU=3.3739s | Wall=3.3740s | Throughput=2963.96

# ========== FINAL RESULTS ==========

# PYTORCH BASELINE
# Accuracy:      69.94%
# GPU median:    3.1134s
# GPU mean:      3.2602s
# GPU P95:       3.9378s
# Wall median:   3.1135s
# GPU min/max:   3.0569/4.2213s

# TRITON HYBRID
# Accuracy:      69.95%
# GPU median:    3.4218s
# GPU mean:      3.6826s
# GPU P95:       4.6196s
# Wall median:   3.4219s
# GPU min/max:   3.3739/4.7368s

# ========== FINAL COMPARISON ==========
# Baseline median: 3.1134s
# Hybrid median:   3.4218s
# Median paired speedup: 0.9043x
# Mean paired speedup:   0.8977x
# Baseline is faster by paired median.

# Final benchmark completed.