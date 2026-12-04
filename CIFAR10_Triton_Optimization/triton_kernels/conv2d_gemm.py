import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def implicit_gemm_conv2d_kernel(X, W, Y, N: tl.constexpr, C_IN: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
                                C_OUT: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr, H_OUT: tl.constexpr,
                                W_OUT: tl.constexpr, STRIDE: tl.constexpr, PADDING: tl.constexpr, 
                                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):

    # Which output tile are we calculating?
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch_idx = tl.program_id(2)

    K: tl.constexpr = C_IN * KH * KW
    P: tl.constexpr = H_OUT * W_OUT

    # M dimension: output spatial positions
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    # N dimension: output channels / filters
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Accumulator
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Reduction over K dimension
    for k_start in range(tl.cdiv(K, BLOCK_K)):

        k = k_start * BLOCK_K + tl.arange(0, BLOCK_K)

        # Decode output positions
        oh = m // W_OUT
        ow = m % W_OUT

        # Decode flattened kernel position
        ci = k // (KH * KW)
        kh = (k // KW) % KH
        kw = k % KW

        # Corresponding input positions
        ih = oh[:, None] * STRIDE - PADDING + kh[None, :]
        iw = ow[:, None] * STRIDE - PADDING + kw[None, :]

        # Input memory offsets
        x_offsets = (batch_idx * C_IN * H * WIDTH + ci[None, :] * H * WIDTH + ih * WIDTH + iw)

        # Input validity mask
        x_mask = ((m[:, None] < P) & (k[None, :] < K) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < WIDTH))

        # Load input patches directly
        a = tl.load(X + x_offsets, mask=x_mask, other=0.0)

        # Load flattened filters
        w_offsets = k[:, None] * C_OUT + n[None, :]

        w_mask = ((k[:, None] < K) & (n[None, :] < C_OUT))

        b = tl.load(W + (n[None, :] * K + k[:, None]), mask=w_mask, other=0.0)

        # Matrix multiplication
        # acc = tl.dot(a, b, acc, input_precision="ieee")
        acc = tl.dot(a, b, acc)

    # Store output in NCHW layout
    y_offsets = (batch_idx * C_OUT * P + n[None, :] * P + m[:, None])

    y_mask = ((m[:, None] < P) & (n[None, :] < C_OUT))

    tl.store(Y + y_offsets, acc, mask=y_mask)



def triton_conv2d_gemm(x, weight, stride=1, padding=0, BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, num_warps=4):
    assert x.is_cuda and weight.is_cuda
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.dtype == torch.float16
    assert weight.dtype == torch.float16

    N, C_IN, H, WIDTH = x.shape
    C_OUT, _, KH, KW = weight.shape

    H_OUT = (H + 2 * padding - KH) // stride + 1
    W_OUT = (WIDTH + 2 * padding - KW) // stride + 1

    output = torch.empty((N, C_OUT, H_OUT, W_OUT), device=x.device, dtype=torch.float32)

    # BLOCK_M = 32
    # BLOCK_N = 32
    # BLOCK_K = 32

    grid = (triton.cdiv(H_OUT * W_OUT, BLOCK_M), triton.cdiv(C_OUT, BLOCK_N), N)

    implicit_gemm_conv2d_kernel[grid](x, weight, output, N, C_IN, H, WIDTH, C_OUT, KH, KW, 
                                      H_OUT, W_OUT, stride, padding, BLOCK_M, BLOCK_N, BLOCK_K, num_warps=num_warps)

    return output


def benchmark(fn, warmup=30, iterations=100):

    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(iterations):
        fn()

    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iterations


if __name__ == "__main__":

    torch.manual_seed(42)

    device = "cuda"

    ATOL = 3e-2
    RTOL = 1e-2

    x = torch.randn(16, 16, 64, 64, device=device, dtype=torch.float16).contiguous()

    weight = torch.randn(64, 16, 3, 3, device=device, dtype=torch.float16).contiguous()

    # PyTorch reference
    pytorch_output = F.conv2d(x, weight, stride=1, padding=1)

    # Triton implementation
    triton_output = triton_conv2d_gemm(x, weight, stride=1, padding=1)

    reference = pytorch_output.float()
    result = triton_output.float()
    # Correctness
    max_error = (reference - result).abs().max().item()

    mean_error = (reference - result).abs().mean().item()

    print("PyTorch shape:", pytorch_output.shape)
    print("Triton shape:", triton_output.shape)
    print("Max error:", max_error)
    print("Mean error:", mean_error)

    print("Allclose:", torch.allclose(reference, result, atol=ATOL, rtol=RTOL))

    # Benchmark
    pytorch_time = benchmark(lambda: F.conv2d(x, weight, padding=1))

    triton_time = benchmark(lambda: triton_conv2d_gemm(x, weight, padding=1))

    print(f"\nPyTorch Conv2D: {pytorch_time:.4f} ms")
    print(f"Triton GEMM Conv2D: {triton_time:.4f} ms")
    print(f"Speedup: {pytorch_time / triton_time:.3f}x")


    configs = [
        (16, 16, 32, 2),
        (16, 32, 32, 2),
        (32, 32, 32, 4),
        (32, 64, 32, 4),
        (64, 32, 32, 4),
        (64, 64, 32, 4),
        (32, 64, 64, 4),
        (64, 64, 64, 4),
    ]

    results = []

    print("\n===== CONFIGURATION BENCHMARK =====")

    for bm, bn, bk, warps in configs:

        fn = lambda: triton_conv2d_gemm(x, weight, stride=1, padding=1, 
                                        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps)

        # Correctness
        output = fn()

        reference = pytorch_output.float()
        result = output.float()

        max_error = (reference - result).abs().max().item()
        mean_error = (reference - result).abs().mean().item()

        correct = torch.allclose(reference, result, atol=ATOL, rtol=RTOL)

        if not correct:
            print(
                f"FAILED: BM={bm}, BN={bn}, BK={bk}, "
                f"warps={warps} | Max error={max_error:.6f}"
            )
            continue

        # Performance
        latency = benchmark(fn, warmup=30, iterations=100)

        results.append({
            "BM": bm,
            "BN": bn,
            "BK": bk,
            "warps": warps,
            "latency": latency,
            "max_error": max_error
        })

        print(
            f"BM={bm}, BN={bn}, BK={bk}, "
            f"warps={warps} | "
            f"Latency={latency:.5f} ms | "
            f"Max error={max_error:.6f} | "
            f"Correct={correct}"
        )


    # Full FP32 reference
    fp32_reference = F.conv2d(x.float(), weight.float(), stride=1, padding=1)

    # Compare Triton FP16 computation against FP32 reference
    triton_fp32 = triton_output.float()

    error = (fp32_reference - triton_fp32).abs()

    print("\n===== FP32 ACCURACY CHECK =====")
    print("Max absolute error:", error.max().item())
    print("Mean absolute error:", error.mean().item())

    print("RMSE:", torch.sqrt(torch.mean(error ** 2)).item())


    # Sort by latency
    results.sort(key=lambda item: item["latency"])

    print("\n===== RANKING =====")

    for rank, result in enumerate(results, 1):
        print(f"{rank}. {result}")

    if results:
        print("\nBEST CONFIGURATION:")
        print(results[0])


# PyTorch shape: torch.Size([16, 64, 64, 64])
# Triton shape: torch.Size([16, 64, 64, 64])
# Max error: 0.02785491943359375
# Mean error: 0.0016533995512872934
# Allclose: True

# PyTorch Conv2D: 0.3920 ms
# Triton GEMM Conv2D: 0.2288 ms
# Speedup: 1.713x

# ===== CONFIGURATION BENCHMARK =====
# BM=16, BN=16, BK=32, warps=2 | Latency=0.49767 ms | Max error=0.027855 | Correct=True
# BM=16, BN=32, BK=32, warps=2 | Latency=0.28340 ms | Max error=0.027855 | Correct=True
# BM=32, BN=32, BK=32, warps=4 | Latency=0.22469 ms | Max error=0.027855 | Correct=True
# BM=32, BN=64, BK=32, warps=4 | Latency=0.19643 ms | Max error=0.027855 | Correct=True
# BM=64, BN=32, BK=32, warps=4 | Latency=0.19460 ms | Max error=0.027855 | Correct=True
# BM=64, BN=64, BK=32, warps=4 | Latency=0.20474 ms | Max error=0.027855 | Correct=True
# BM=32, BN=64, BK=64, warps=4 | Latency=0.22955 ms | Max error=0.027855 | Correct=True
# BM=64, BN=64, BK=64, warps=4 | Latency=0.19191 ms | Max error=0.027855 | Correct=True

# ===== FP32 ACCURACY CHECK =====
# Max absolute error: 6.103515625e-05
# Mean absolute error: 2.823540853569284e-06
# RMSE: 4.145163529756246e-06

# ===== RANKING =====
# 1. {'BM': 64, 'BN': 64, 'BK': 64, 'warps': 4, 'latency': 0.19190719604492187, 'max_error': 0.02785491943359375}
# 2. {'BM': 64, 'BN': 32, 'BK': 32, 'warps': 4, 'latency': 0.19460063934326172, 'max_error': 0.02785491943359375}
# 3. {'BM': 32, 'BN': 64, 'BK': 32, 'warps': 4, 'latency': 0.1964339256286621, 'max_error': 0.02785491943359375}
# 4. {'BM': 64, 'BN': 64, 'BK': 32, 'warps': 4, 'latency': 0.2047385597229004, 'max_error': 0.02785491943359375}
# 5. {'BM': 32, 'BN': 32, 'BK': 32, 'warps': 4, 'latency': 0.22468608856201172, 'max_error': 0.02785491943359375}
# 6. {'BM': 32, 'BN': 64, 'BK': 64, 'warps': 4, 'latency': 0.22955007553100587, 'max_error': 0.02785491943359375}
# 7. {'BM': 16, 'BN': 32, 'BK': 32, 'warps': 2, 'latency': 0.2834022331237793, 'max_error': 0.02785491943359375}
# 8. {'BM': 16, 'BN': 16, 'BK': 32, 'warps': 2, 'latency': 0.4976742553710938, 'max_error': 0.02785491943359375}

# BEST CONFIGURATION:
# {'BM': 64, 'BN': 64, 'BK': 64, 'warps': 4, 'latency': 0.19190719604492187, 'max_error': 0.02785491943359375}