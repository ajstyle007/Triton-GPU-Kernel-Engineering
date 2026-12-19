import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from models.tiny_transformer import TransformerBlock

B = 1
S = 128
D = 128

model = TransformerBlock(hidden_dim=D, num_heads=4, intermediate_dim=512, max_seq_len=S).cuda()

x = torch.randn(B, S, D, device="cuda")

with torch.no_grad():
    y = model(x)

print("Input:", x.shape)
print("Output:", y.shape)
print("Device:", y.device)
print("All finite:", torch.isfinite(y).all().item())
print("Parameters:", sum(p.numel() for p in model.parameters()))
