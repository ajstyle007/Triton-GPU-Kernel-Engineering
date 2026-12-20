import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch

from models.tiny_transformer import TinyTransformer

device = "cuda" if torch.cuda.is_available() else "cpu"

# Initialize model
model = TinyTransformer().to(device)
model.eval()

# Random prompt containing 8 tokens
input_ids = torch.randint(0, 1000, (1, 8), device=device)

print("Input prompt:", input_ids)
print("Input shape:", input_ids.shape)

# Generate 10 new tokens
output = model.generate(input_ids, max_new_tokens=10)

print("\nGenerated sequence:", output)
print("Output shape:", output.shape)
print("Generated tokens:", output.shape[1] - input_ids.shape[1])
