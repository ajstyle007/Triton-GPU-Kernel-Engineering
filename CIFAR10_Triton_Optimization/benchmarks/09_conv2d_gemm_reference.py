import torch
import torch.nn.functional as F

torch.manual_seed(42)

device = "cuda"

# Input
x = torch.randn(4, 3, 32, 32, device=device, dtype=torch.float32)

# Convolution filters
weight = torch.randn(16, 3, 3, 3, device=device, dtype=torch.float32)

# Standard Conv2D reference
y_conv = F.conv2d(x, weight, padding=1)

# im2col transformation
patches = F.unfold(x, kernel_size=3, padding=1)

# Flatten filters
filters = weight.view(16, -1)

# GEMM
y_gemm = filters @ patches
# print("y_gemm", y_gemm)

# Reshape to NCHW
y_gemm = y_gemm.view(4, 16, 32, 32)

# print("x", x)
# print("weight", weight)
# print("y_conv", y_conv)
# print("patches", patches)
# print("filters", filters)
# print("y_gemm", y_gemm)


print("Input:", x.shape)
print("Patches:", patches.shape)
print("Filters:", filters.shape)
print("GEMM output:", y_gemm.shape)

print("Max error:", (y_conv - y_gemm).abs().max().item())

print("Allclose:", torch.allclose(y_conv, y_gemm, atol=1e-4, rtol=1e-4))
