import os
import sys
import torch
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model

# Configuration
DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 50
ITERATIONS = 200

# Load model
model = create_model(num_classes=10).to(DEVICE)

checkpoint = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))

model.eval()

# Dummy input
x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)

print("Model loaded!")
print("GPU:", torch.cuda.get_device_name())

# Warm-up
with torch.inference_mode():
    for _ in range(WARMUP):
        _ = model(x)

torch.cuda.synchronize()

# Benchmark using CUDA Events
times = []


with torch.inference_mode():
    for _ in range(ITERATIONS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        _ = model(x)
        end.record()

        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

# Statistics
times = np.array(times)

avg_latency = np.mean(times)
median_latency = np.median(times)
p95_latency = np.percentile(times, 95)

throughput = BATCH_SIZE / (avg_latency / 1000)

print("\n========== GPU INFERENCE BENCHMARK ==========")
print(f"Batch size: {BATCH_SIZE}")
print(f"Warm-up iterations: {WARMUP}")
print(f"Measured iterations: {ITERATIONS}")
print(f"Average batch latency: {avg_latency:.4f} ms")
print(f"Median batch latency: {median_latency:.4f} ms")
print(f"P95 batch latency: {p95_latency:.4f} ms")
print(f"Throughput: {throughput:.2f} images/sec")
print(f"Average per-image latency: {avg_latency / BATCH_SIZE:.4f} ms")