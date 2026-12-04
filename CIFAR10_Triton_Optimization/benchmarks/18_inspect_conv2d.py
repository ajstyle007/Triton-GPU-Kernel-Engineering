
import os
import sys
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model

DEVICE = "cuda"

model = create_model(num_classes=10).to(DEVICE)

checkpoint_path = os.path.join(
    BASE_DIR, "models", "mobilenet_cifar10.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

# Actual MobileNet stem convolution
conv = model.features[0][0]

# Same input dimensions used in validation
x = torch.randn(16, 3, 96, 96, device=DEVICE)

with torch.inference_mode():
    y = conv(x)

print("\n========== ACTUAL CONV2D PROPERTIES ==========")

print("Input shape:", x.shape)
print("Input dtype:", x.dtype)
print("Input contiguous:", x.is_contiguous())

print("\nWeight shape:", conv.weight.shape)
print("Weight dtype:", conv.weight.dtype)
print("Weight contiguous:", conv.weight.is_contiguous())

print("\nStride:", conv.stride)
print("Padding:", conv.padding)
print("Groups:", conv.groups)

print("\nOutput shape:", y.shape)
print("Output dtype:", y.dtype)
print("Output contiguous:", y.is_contiguous())

print("\n========== CONV2D DETAILS ==========")
print("Input channels:", conv.in_channels)
print("Output channels:", conv.out_channels)
print("Kernel size:", conv.kernel_size)
