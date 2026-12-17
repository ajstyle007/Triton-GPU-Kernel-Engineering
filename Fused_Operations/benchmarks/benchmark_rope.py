import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
import triton

from triton_kernels.rope_triton import apply_rope


# ============================================================
# CONFIGURATION
# ============================================================

torch.manual_seed(42)

device = "cuda"

B = 2
H = 8
S = 128
D = 64

# ============================================================
# 1. CREATE INPUT
# ============================================================

# Input shape: [B, H, S, D]
x = torch.randn(B, H, S, D, device=device, dtype=torch.float32)


# ============================================================
# 2. PYTORCH REFERENCE IMPLEMENTATION
# ============================================================

def pytorch_rope(x):

    B, H, S, D = x.shape

    # Generate dimension pair indices:
    # 0, 1, 2, 3, ...
    pair_idx = torch.arange(D // 2, device=x.device, dtype=torch.float32)

    # Calculate inverse frequencies
    inv_freq = 1.0 / (10000.0 ** (2.0 * pair_idx / D))

    # Token positions: 0, 1, 2, ... S-1
    positions = torch.arange(S, device=x.device, dtype=torch.float32)

    # Calculate rotation angles
    # Shape: [S, D//2]
    angles = torch.outer(positions, inv_freq)

    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]

    # Split interleaved even and odd dimensions
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    # Apply rotation
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    # Interleave even and odd results
    output = torch.stack([out_even, out_odd], dim=-1)

    return output.flatten(-2)

# ============================================================
# 3. PYTORCH REFERENCE
# ============================================================

reference = pytorch_rope(x)


# ============================================================
# 4. TRITON IMPLEMENTATION
# ============================================================

triton_output = apply_rope(x)


# ============================================================
# 5. CORRECTNESS TEST
# ============================================================

torch.cuda.synchronize()

max_error = (reference - triton_output).abs().max().item()

correct = torch.allclose(reference, triton_output, atol=1e-4, rtol=1e-4)

print("\n========== RoPE CORRECTNESS ==========")

print(f"Input shape: {tuple(x.shape)}")
print(f"Output shape: {tuple(triton_output.shape)}")
print(f"Maximum error: {max_error:.8f}")
print(f"Correct: {correct}")

assert correct, "RoPE correctness test failed!"

print("\nRoPE correctness passed!")


# ========== RoPE CORRECTNESS ==========
# Input shape: (2, 8, 128, 64)
# Output shape: (2, 8, 128, 64)
# Maximum error: 0.00002724
# Correct: True

# RoPE correctness passed!



# ============================================================
# 6. PERFORMANCE BENCHMARK
# ============================================================

# Warmup GPU
for _ in range(20):
    pytorch_rope(x)
    apply_rope(x)

torch.cuda.synchronize()


# Benchmark PyTorch
pytorch_ms = triton.testing.do_bench(lambda: pytorch_rope(x))


# Benchmark Triton
triton_ms = triton.testing.do_bench(lambda: apply_rope(x))

# Calculate speedup
speedup = pytorch_ms / triton_ms


print("\n========== RoPE PERFORMANCE ==========")

print(f"PyTorch: {pytorch_ms:.6f} ms")
print(f"Triton:  {triton_ms:.6f} ms")

print(f"Speedup: {speedup:.3f}x")

if speedup > 1:
    print("Triton is faster.")
else:
    print("PyTorch is faster.")


# ========== RoPE CORRECTNESS ==========
# Input shape: (2, 8, 128, 64)
# Output shape: (2, 8, 128, 64)
# Maximum error: 0.00002724
# Correct: True

# RoPE correctness passed!

# ========== RoPE PERFORMANCE ==========
# PyTorch: 0.224201 ms
# Triton:  0.013926 ms
# Speedup: 16.100x
# Triton is faster.