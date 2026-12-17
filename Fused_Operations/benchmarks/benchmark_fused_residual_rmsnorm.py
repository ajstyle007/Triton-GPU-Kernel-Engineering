import torch
import triton
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from triton_kernels.fused_residual_rmsnorm import fused_residual_rmsnorm


def pytorch_reference(x, residual, gamma, eps=1e-5):
    z = x + residual

    mean_square = torch.mean(z * z, dim=-1, keepdim=True)

    return z * torch.rsqrt(mean_square + eps) * gamma


def benchmark(fn, warmup=50, rep=200):

    return triton.testing.do_bench(fn, warmup=warmup, rep=rep)


def main():
    device = "cuda"

    batch = 256 #128 #32 #128
    hidden_size = 4096 #4096 #512 #1024

    x = torch.randn(batch, hidden_size, device=device, dtype=torch.float32)

    residual = torch.randn_like(x)

    gamma = torch.randn(hidden_size, device=device, dtype=torch.float32)


    print("GPU:", torch.cuda.get_device_name())
    print(f"Shape: ({batch}, {hidden_size})")

    # PyTorch reference
    reference = pytorch_reference(x, residual, gamma)

    # Triton implementation
    output = fused_residual_rmsnorm(x, residual, gamma)

    # Correctness
    max_error = torch.max(torch.abs(reference - output)).item()

    print("\n---------- CORRECTNESS ----------")
    print("Maximum error:", max_error)
    print("Correct:", torch.allclose(reference, output, atol=1e-4, rtol=1e-4))

    # Benchmark
    pytorch_time = benchmark(lambda: pytorch_reference(x, residual, gamma))

    triton_time = benchmark(lambda: fused_residual_rmsnorm(x, residual, gamma))

    print("\n---------- PERFORMANCE ----------")
    print(f"PyTorch: {pytorch_time:.6f} ms")
    print(f"Triton:  {triton_time:.6f} ms")
    print(f"Speedup: {pytorch_time / triton_time:.3f}x")


if __name__ == "__main__":
    main()


# GPU: NVIDIA GeForce RTX 2050
# Shape: (128, 1024)

# ---------- CORRECTNESS ----------
# Maximum error: 9.5367431640625e-07
# Correct: True

# ---------- PERFORMANCE ----------
# PyTorch: 0.049114 ms
# Triton:  0.018126 ms
# Speedup: 2.710x
 


# Complete benchmark results
# All correctness tests passed
# Shape (B, N)	  PyTorch	Triton	   Speedup
# (32, 512)	     0.0273 ms	0.0070 ms	3.91×
# (128, 1024)	     0.0491 ms	0.0181 ms	2.71×
# (128, 4096)	     0.2188 ms	0.0618 ms	3.54×
# (256, 4096)	     0.4165 ms	0.1210 ms	3.44×

# What do these results tell us?
# - Small workload par bhi fusion ka benefit mila.
# - Hidden size 4096 hone par bhi kernel correct raha.
# - Batch size double karne par latency approximately double hui.
# - Maximum error sirf 1.91e-06 raha.