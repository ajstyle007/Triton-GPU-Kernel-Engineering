import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from models.tiny_transformer import TinyTransformer

# Configuration
B = 1
S = 128
VOCAB_SIZE = 1000

# Initialize model
model = TinyTransformer(vocab_size=VOCAB_SIZE, hidden_dim=128, num_heads=4,
                        num_layers=2, intermediate_dim=512, max_seq_len=128).cuda()

# Random token IDs
input_ids = torch.randint(0, VOCAB_SIZE, (B, S), device="cuda")

# Inference
model.eval()

with torch.no_grad():
    logits = model(input_ids)

# Inspect output
print("Input shape:", input_ids.shape)
print("Logits shape:", logits.shape)
print("Device:", logits.device)

print("Total parameters:", sum(p.numel() for p in model.parameters()))

print("All finite:", torch.isfinite(logits).all().item())

# Next token prediction at final position
next_token_logits = logits[:, -1, :]

next_token = torch.argmax(next_token_logits, dim=-1)

print("Next token ID:", next_token.item())

# Input shape: torch.Size([1, 128])
# Logits shape: torch.Size([1, 128, 1000])
# Device: cuda:0
# Total parameters: 652928
# All finite: True
# Next token ID: 367