import os
import sys
import torch
from torch.profiler import profile, ProfilerActivity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model

# Configuration
DEVICE = "cuda"
BATCH_SIZE = 16

# Load model
model = create_model(num_classes=10).to(DEVICE)

checkpoint = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))

model.eval()

# Input
x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)

# Warm-up
with torch.inference_mode():
    for _ in range(20):
        model(x)

torch.cuda.synchronize()

# Profile
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True) as prof:

    with torch.inference_mode():
        for _ in range(20):
            model(x)

    torch.cuda.synchronize()


# Results
print("\n========== TOP GPU OPERATIONS ==========")

print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=20
    )
)

# Save profiler trace
trace_path = os.path.join(BASE_DIR, "benchmarks", "profile_trace.json")

prof.export_chrome_trace(trace_path)

print("\nProfiler trace saved:", trace_path)

