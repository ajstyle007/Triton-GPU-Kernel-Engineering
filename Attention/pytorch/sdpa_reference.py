import torch
import torch.nn.functional as F

# Configuration
DEVICE = "cuda"
BATCH_SIZE = 1
NUM_HEADS = 1
SEQ_LEN = 128
HEAD_DIM = 64

# Reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

print("GPU:", torch.cuda.get_device_name())

# Generate Q, K, V
q = torch.randn(
    BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM,
    device=DEVICE, dtype=torch.float32
)

k = torch.randn_like(q)
v = torch.randn_like(q)

# PyTorch Scaled Dot Product Attention
with torch.inference_mode():
    output = F.scaled_dot_product_attention(q, k, v, is_causal=True)


print("\n========== SDPA REFERENCE ==========")
print("Q shape:", q.shape)
print("K shape:", k.shape)
print("V shape:", v.shape)
print("Output shape:", output.shape)

print("\nOutput statistics:")
print("Mean:", output.mean().item())
print("Std:", output.std().item())
print("Min:", output.min().item())
print("Max:", output.max().item())

print("\nNaN check:", torch.isnan(output).any().item())
print("Inf check:", torch.isinf(output).any().item())

print("\nReference implementation completed!")