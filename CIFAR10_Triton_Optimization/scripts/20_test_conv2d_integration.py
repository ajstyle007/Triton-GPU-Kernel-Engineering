import os
import sys
import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)


from models.model import create_model
from triton_kernels.conv2d_module import replace_conv2d_with_triton

DEVICE = "cuda"

# Load two identical models
pytorch_model = create_model(num_classes=10).to(DEVICE).eval()
triton_model = create_model(num_classes=10).to(DEVICE).eval()

triton_model.load_state_dict(pytorch_model.state_dict())

# Replace only features.2.block.0.0
replace_conv2d_with_triton(triton_model, "features.2.block.0.0")

# Test input
x = torch.randn(16, 3, 96, 96, device=DEVICE)

with torch.inference_mode():
    pytorch_output = pytorch_model(x)
    triton_output = triton_model(x)

torch.cuda.synchronize()

error = (pytorch_output - triton_output).abs()

print("\n========== MODEL INTEGRATION CHECK ==========")
print("PyTorch output shape:", pytorch_output.shape)
print("Triton output shape:", triton_output.shape)
print("Maximum error:", error.max().item())
print("Mean error:", error.mean().item())

print("Allclose:", torch.allclose(pytorch_output, triton_output, rtol=1e-4, atol=1e-5))

print("Prediction agreement:", (pytorch_output.argmax(1) == triton_output.argmax(1)).float().mean().item() * 100, "%")
