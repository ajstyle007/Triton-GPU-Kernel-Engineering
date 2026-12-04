# Convolution (2D Convolution).

# Step 1 — What is Convolution?
# Convolution is an operation that extracts features from images.
# Examples:

# Edge detection
# Texture detection
# Shape detection
# Image feature extraction

# It is widely used in CNNs (Convolutional Neural Networks).
# Basic idea: A small matrix, called a kernel or filter, slides over an input matrix and performs multiplication and addition at each position.

# Input matrix:
# A=[[[1,2,3],
#     [4,5,6],
#     [7,8,9]]]

# Kernel:
# K = [[1,0],
#      [0,-1]]

# for first position (1x1)+(2x0)+(4x0)+(5x-1) = -4

# The kernel will slide in this same way and produce the output matrix:
# O = [[-4, -4],
#      [-4, -4]]

# Note: In deep learning libraries, Conv2d technically performs cross-correlation; the kernel is not flipped.

import torch
import torch.nn.functional as F

A = torch.tensor(
    [[
        [1., 2., 3.],
        [4., 5., 6.],
        [7., 8., 9.]
    ]],
    device="cuda"
)

# Batch and channel dimensions
A = A.unsqueeze(0)

K = torch.tensor(
    [[
        [[1., 0.],
         [0., -1.]]
    ]],
    device="cuda"
)

output = F.conv2d(A, K)

print("Input Shape:", A.shape)
print("Kernel Shape:", K.shape)
print("Output:", output)
print("Output Shape:", output.shape)

# Input Shape: torch.Size([1, 1, 3, 3])
# Kernel Shape: torch.Size([1, 1, 2, 2])
# Output: tensor([[[[-4., -4.],
#           [-4., -4.]]]], device='cuda:0')
# Output Shape: torch.Size([1, 1, 2, 2])


# Step 2 — How is output shape calculated?
# In convolution, output dimensions depend on:
# Input size: H x W
# Kernel size: K_H x K_W
# Padding: P
# Stride: S

# Formula:  H_out = [(H + 2P - K_H) / S] + 1
#           W_out = [(W + 2P - K_W) / S] + 1

# in above eg
# Parameter	  Value
# Input H, W	  3, 3
# Kernel H, W	  2, 2
# Padding	      0
# Stride	      1
# Output H, W	  2, 2

# Step 3 — Stride experiment
output = F.conv2d(A, K, stride=2)

output_padding = F.conv2d(A, K, padding=1)

print("Stride 2:", output.shape)
print("Padding 1:", output_padding.shape)

# Stride 2: torch.Size([1, 1, 1, 1])
# Padding 1: torch.Size([1, 1, 4, 4])



import torch
import torch.nn.functional as F

# 3 input channels
A = torch.randn(1, 3, 5, 5, device="cuda")

# 2 output channels, 3 input channels
K = torch.randn(2, 3, 3, 3, device="cuda")

output = F.conv2d(A, K)

print("Input Shape:", A.shape)
print("Kernel Shape:", K.shape)
print("Output Shape:", output.shape)


import torch
import torch.nn.functional as F

A = torch.ones((1, 2, 3, 3), device="cuda")

K = torch.ones((1, 2, 2, 2), device="cuda")

output = F.conv2d(A, K)

print("Input:", A)
print("Kernel:", K)
print("Output:", output)