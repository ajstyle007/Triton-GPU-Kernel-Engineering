import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from models.mlp import SwiGLU

B = 1
S = 128
D = 128

model = SwiGLU(hidden_dim=128, intermediate_dim=512).cuda()

x = torch.randn(B, S, D, device="cuda")

with torch.no_grad():
    y = model(x)

print("Input:", x.shape)
print("Output:", y.shape)
print("Device:", y.device)
print("All finite:", torch.isfinite(y).all().item())
