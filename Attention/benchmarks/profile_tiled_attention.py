import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import torch
import torch.nn.functional as F
import triton

from triton_kernels.tiled_attention import tiled_attention


DEVICE = "cuda"

B, H, N, D = 1, 1, 512, 64

BLOCK_M = 32
BLOCK_N = 32
BLOCK_D = 64


# --------------------------------------------------
# 1. Input
# --------------------------------------------------

torch.manual_seed(42)

q = torch.randn(B, H, N, D, device=DEVICE)
k = torch.randn_like(q)
v = torch.randn_like(q)


# --------------------------------------------------
# 2. Compile and warmup
# --------------------------------------------------

for _ in range(10):
    output = tiled_attention(
        q, k, v,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
    )

torch.cuda.synchronize()


# --------------------------------------------------
# 3. Correctness (outside profiling range)
# --------------------------------------------------

with torch.inference_mode():
    reference = F.scaled_dot_product_attention(
        q, k, v, is_causal=True
    )

    error = (reference - output).abs().max().item()

    correct = torch.allclose(
        reference,
        output,
        rtol=1e-4,
        atol=1e-5,
    )

print("GPU:", torch.cuda.get_device_name())
print("Configuration:", BLOCK_M, BLOCK_N, BLOCK_D)
print("Maximum error:", error)
print("Correct:", correct)


# --------------------------------------------------
# 4. Isolated target kernel
# --------------------------------------------------

assert correct, "Kernel correctness failed!"

torch.cuda.synchronize()

with torch.inference_mode():
    torch.cuda.nvtx.range_push("TILED_ATTENTION_PROFILE")

    output = tiled_attention(
        q, k, v,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
    )

    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()


print("Profiling completed.")
