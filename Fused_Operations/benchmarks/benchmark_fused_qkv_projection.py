import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
import triton

from triton_kernels.fused_qkv_projection import fused_qkv_projection

# Reproducible random values
torch.manual_seed(42)

device = "cuda"

# --------------------------------------------------
# 1. Input dimensions
# --------------------------------------------------

B = 2
S = 128
D = 64

# Input: [B, S, D]
x = torch.randn(B, S, D, device=device, dtype=torch.float32)

# Three independent projection weights
Wq = torch.randn(D, D, device=device, dtype=torch.float32)
Wk = torch.randn(D, D, device=device, dtype=torch.float32)
Wv = torch.randn(D, D, device=device, dtype=torch.float32)


# --------------------------------------------------
# 2. Prepare combined QKV weights
# --------------------------------------------------

# [D, D] + [D, D] + [D, D]
# Combined shape: [D, 3*D]

Wqkv = torch.cat([Wq, Wk, Wv], dim=1).contiguous()


# --------------------------------------------------
# 3. PyTorch reference implementation
# --------------------------------------------------

# Three separate matrix multiplications

Q_ref = x @ Wq
K_ref = x @ Wk
V_ref = x @ Wv


# --------------------------------------------------
# 4. Triton fused implementation
# --------------------------------------------------

# One kernel calculates all three projections

output = fused_qkv_projection(x, Wqkv)

# Split combined output into Q, K and V
Q_triton = output[..., :D]
K_triton = output[..., D:2*D]
V_triton = output[..., 2*D:]


# --------------------------------------------------
# 5. Correctness testing
# --------------------------------------------------

print("\n========== CORRECTNESS TEST ==========")

for name, actual, expected in [
    ("Q", Q_triton, Q_ref),
    ("K", K_triton, K_ref),
    ("V", V_triton, V_ref),
]:

    max_error = (actual - expected).abs().max().item()

    correct = torch.allclose(actual, expected, atol=1e-4, rtol=1e-4)

    print(f"\n{name} Projection")
    print(f"Maximum error: {max_error:.8f}")
    print(f"Correct: {correct}")


# --------------------------------------------------
# 6. Overall correctness
# --------------------------------------------------

assert torch.allclose(Q_triton, Q_ref, atol=1e-4, rtol=1e-4)
assert torch.allclose(K_triton, K_ref, atol=1e-4, rtol=1e-4)
assert torch.allclose(V_triton, V_ref, atol=1e-4, rtol=1e-4)

print("\nAll QKV projections passed!")




# --------------------------------------------------
# 7. Performance Benchmark
# --------------------------------------------------

def pytorch_separate_qkv():
    Q = x @ Wq
    K = x @ Wk
    V = x @ Wv
    return Q, K, V


def triton_fused_qkv():
    return fused_qkv_projection(x, Wqkv)


# Warmup and benchmark
torch.cuda.synchronize()

pytorch_ms = triton.testing.do_bench(pytorch_separate_qkv)

triton_ms = triton.testing.do_bench(triton_fused_qkv)

speedup = pytorch_ms / triton_ms

print("\n========== PERFORMANCE BENCHMARK ==========")

print(f"PyTorch (3 GEMMs): {pytorch_ms:.6f} ms")
print(f"Triton (1 fused GEMM): {triton_ms:.6f} ms")
print(f"Speedup: {speedup:.3f}x")

if speedup > 1:
    print("Triton fused kernel is faster.")
else:
    print("PyTorch is faster.")
