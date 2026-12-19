import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from models.rope import RoPE

B = 1
H = 4
S = 128
D = 32

x = torch.randn(B, H, S, D, device="cuda")

rope = RoPE(D, max_seq_len=S).cuda()

y = rope(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)
print("Device:", y.device)
print("All finite:", torch.isfinite(y).all().item())
