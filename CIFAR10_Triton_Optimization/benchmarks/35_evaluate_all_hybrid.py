import os
import sys
import time
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from models.model import create_model
from triton_kernels.hybrid_model import replace_selected_layers

# Load the exact same validation loader
import importlib.util

dataset_path = os.path.join(BASE_DIR, "scripts", "01_dataset.py")
spec = importlib.util.spec_from_file_location("dataset", dataset_path)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)

val_loader = dataset.val_loader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint_path = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

# Load baseline
baseline = create_model(num_classes=10).to(DEVICE)
baseline.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
baseline.eval()

# Load hybrid with identical weights
hybrid = create_model(num_classes=10).to(DEVICE)
hybrid.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
hybrid.eval()

# Replace selected layers with Triton implementations
hybrid = replace_selected_layers(hybrid, batch_norm=True, 
                                 conv2d_layers=["features.2.block.0.0"],
                                 depthwise_layers=["features.3.block.1.0"]
                                )

print("Device:", DEVICE)
print("Baseline and hybrid models loaded.")

def evaluate(model, name):
    correct = 0
    total = 0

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
    accuracy = 100 * correct / total

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Time: {elapsed:.2f} sec")
    print(f"Throughput: {total / elapsed:.2f} images/sec")

    return accuracy

# Run evaluation
print("\n========== BASELINE EVALUATION ==========")
baseline_acc = evaluate(baseline, "PyTorch Baseline")

print("\n========== HYBRID EVALUATION ==========")
hybrid_acc = evaluate(hybrid, "Triton Hybrid")

print("\n========== ACCURACY COMPARISON ==========")
print(f"Baseline: {baseline_acc:.2f}%")
print(f"Hybrid:   {hybrid_acc:.2f}%")
print(f"Difference: {hybrid_acc - baseline_acc:+.2f}%")
