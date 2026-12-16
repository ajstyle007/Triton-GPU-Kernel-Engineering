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

    batch = 128
    hidden_size = 1024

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
 