import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import torch

from models.model import create_model
from triton_kernels.hybrid_model import replace_selected_layers

DEVICE = "cuda"
BATCH_SIZE = 16

# 1. Create baseline model
baseline = create_model(num_classes=10).to(DEVICE).eval()

# 2. Create hybrid model with identical weights
hybrid = create_model(num_classes=10).to(DEVICE).eval()
hybrid.load_state_dict(baseline.state_dict())

# 3. Activate all three Triton operations
hybrid = replace_selected_layers(hybrid, batch_norm=True,
                                 conv2d_layers=["features.2.block.0.0"],
                                 depthwise_layers=["features.3.block.1.0"]
                                 )

# 4. Generate test input
x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)

# 5. Forward pass
with torch.inference_mode():
    baseline_output = baseline(x)
    hybrid_output = hybrid(x)

torch.cuda.synchronize()

# 6. Compare outputs
difference = (baseline_output - hybrid_output).abs()

max_error = difference.max().item()
mean_error = difference.mean().item()

print("\n========== HYBRID CORRECTNESS ==========")

print("Baseline output:", tuple(baseline_output.shape))
print("Hybrid output:  ", tuple(hybrid_output.shape))

print("Maximum error:", max_error)
print("Mean error:", mean_error)

print("Allclose:", torch.allclose(baseline_output, hybrid_output, rtol=1e-4, atol=1e-5))

print("Prediction agreement:", 
      (baseline_output.argmax(dim=1)
        == hybrid_output.argmax(dim=1)
    ).float().mean().item() * 100,
    "%"
)

print("\nAll three Triton operations executed successfully.")
