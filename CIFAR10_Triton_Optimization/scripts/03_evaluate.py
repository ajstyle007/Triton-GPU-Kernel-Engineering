import os
import sys
import time
import torch
import torch.nn as nn

# Project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model

# Import dataset
import importlib.util

dataset_path = os.path.join(BASE_DIR, "scripts", "01_dataset.py")
spec = importlib.util.spec_from_file_location("dataset", dataset_path)
dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset)

val_loader = dataset.val_loader

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# Load trained model
model = create_model(num_classes=10).to(DEVICE)

checkpoint_path = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))

model.eval()
print("Model loaded successfully!")

# Evaluation
correct = 0
total = 0

torch.cuda.reset_peak_memory_stats() if DEVICE.type == "cuda" else None

start_time = time.perf_counter()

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

total_time = time.perf_counter() - start_time

accuracy = 100 * correct / total
throughput = total / total_time
avg_batch_latency = total_time / len(val_loader) * 1000

print("\n========== Evaluation Results ==========")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Total images: {total}")
print(f"Total evaluation time: {total_time:.2f} sec")
print(f"Average batch latency: {avg_batch_latency:.3f} ms")
print(f"Throughput: {throughput:.2f} images/sec")

if DEVICE.type == "cuda":
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"Peak GPU memory: {peak_memory:.2f} MB")

