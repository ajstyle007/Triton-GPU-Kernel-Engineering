import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn.functional as F

from triton_kernels.depthwise_horizontal_v2 import triton_depthwise_horizontal_v2

N, C, H, W = 16, 16, 64, 64

x = torch.randn(N, C, H, W, device="cuda")
weight = torch.randn(C, 1, 3, 3, device="cuda")

ref = F.conv2d(x, weight, padding=1, groups=C)
out = triton_depthwise_horizontal_v2(x, weight)

print("Max error:", (ref - out).abs().max().item())
print("Mean error:", (ref - out).abs().mean().item())
print("Correct:", torch.allclose(ref, out, atol=1e-4, rtol=1e-4))
