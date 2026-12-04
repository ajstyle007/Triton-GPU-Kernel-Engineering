import os
import sys
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model
from triton_kernels.batch_norm import triton_batch_norm

DEVICE = "cuda"

# Load trained model
model = create_model(num_classes=10).to(DEVICE)

checkpoint = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))

model.eval()

# Select first convolution and BatchNorm
conv = model.features[0][0]
bn = model.features[0][1]

# Input
x = torch.randn(16, 3, 96, 96, device=DEVICE)

with torch.inference_mode():

    # Convolution output
    conv_output = conv(x)

    # PyTorch BatchNorm
    pytorch_output = bn(conv_output)

    # Triton BatchNorm
    triton_output = triton_batch_norm(conv_output, bn)

    torch.cuda.synchronize()


# Compare
max_error = (pytorch_output - triton_output).abs().max().item()

mean_error = (pytorch_output - triton_output).abs().mean().item()

is_correct = torch.allclose(pytorch_output, triton_output, rtol=1e-4, atol=1e-5)

print("========== BATCHNORM CORRECTNESS ==========")
print("Input shape:", conv_output.shape)
print("PyTorch output:", pytorch_output.shape)
print("Triton output:", triton_output.shape)
print("Maximum absolute error:", max_error)
print("Mean absolute error:", mean_error)
print("Correct:", is_correct)


