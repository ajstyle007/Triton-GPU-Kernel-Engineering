import os
import sys
import copy
import time
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.batch_norm_module import TritonBatchNorm2d

# Reuse existing validation loader
import importlib.util

dataset_path = os.path.join(BASE_DIR, "scripts", "01_dataset.py")
spec = importlib.util.spec_from_file_location("dataset", dataset_path)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)

val_loader = dataset.val_loader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load baseline model
baseline = create_model(num_classes=10).to(DEVICE)

checkpoint_path = os.path.join(
    BASE_DIR, "models", "mobilenet_cifar10.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

baseline.load_state_dict(checkpoint)
baseline.eval()

# Create hybrid model: replace ONLY the first BN
hybrid = copy.deepcopy(baseline)

hybrid.features[0][1] = TritonBatchNorm2d(
    hybrid.features[0][1]
).to(DEVICE)

hybrid.eval()

print("Device:", DEVICE)
print("Baseline and single-BN hybrid models loaded.")

# Metrics
total = 0
baseline_correct = 0
hybrid_correct = 0
prediction_matches = 0

max_logit_error = 0.0
total_logit_error = 0.0
total_logit_elements = 0

if DEVICE.type == "cuda":
    torch.cuda.reset_peak_memory_stats()

start_time = time.perf_counter()

with torch.inference_mode():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        baseline_outputs = baseline(images)
        hybrid_outputs = hybrid(images)

        baseline_predictions = baseline_outputs.argmax(dim=1)
        hybrid_predictions = hybrid_outputs.argmax(dim=1)

        baseline_correct += (
            baseline_predictions == labels
        ).sum().item()

        hybrid_correct += (
            hybrid_predictions == labels
        ).sum().item()

        prediction_matches += (
            baseline_predictions == hybrid_predictions
        ).sum().item()

        diff = (baseline_outputs - hybrid_outputs).abs()

        max_logit_error = max(
            max_logit_error,
            diff.max().item()
        )

        total_logit_error += diff.sum().item()
        total_logit_elements += diff.numel()

        total += labels.size(0)

if DEVICE.type == "cuda":
    torch.cuda.synchronize()

total_time = time.perf_counter() - start_time

baseline_accuracy = 100 * baseline_correct / total
hybrid_accuracy = 100 * hybrid_correct / total
agreement = 100 * prediction_matches / total
mean_logit_error = total_logit_error / total_logit_elements

print("\n========== SINGLE BN VALIDATION ==========")
print("Total images:", total)

print(f"Baseline accuracy: {baseline_accuracy:.2f}%")
print(f"Hybrid accuracy:   {hybrid_accuracy:.2f}%")

print(f"Prediction agreement: {agreement:.2f}%")
print(f"Maximum logit error: {max_logit_error:.6f}")
print(f"Mean logit error:    {mean_logit_error:.8f}")

print(f"\nEvaluation time: {total_time:.2f} sec")

if DEVICE.type == "cuda":
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"Peak GPU memory: {peak_memory:.2f} MB")
