import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from models.tiny_transformer import RMSNorm

x = torch.randn(1, 128, 128, device="cuda")

norm = RMSNorm(128).cuda()

y = norm(x)

print("Input:", x.shape)
print("Output:", y.shape)
print("Output mean:", y.mean().item())
print("Output std:", y.std().item())
print("GPU:", y.device)