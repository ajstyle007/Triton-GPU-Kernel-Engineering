import torch
import triton
import triton.language as tl
import triton.testing

@triton.jit
def matmul_kernel(
    A, B, C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ):

    # 1. Output tile position
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 2. In Tile andar row and column indices
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)

    # 3. For K dimension offsets
    ks = tl.arange(0, BK)

    # 4. Accumulator: output tile's running sum
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    # 5. Process K dimension in chunks 
    for start_k in range(tl.cdiv(K, BK)):
        k = start_k * BK + ks

        # A tile: (BM, BK)
        a = tl.load(
            A + rows[:, None] * K + k[None, :],
            mask=(rows[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )

        # B tile: (BK, BN)
        b = tl.load(
            B + k[:, None] * N + cols[None, :],
            mask=(k[:, None] < K) & (cols[None, :] < N),
            other=0.0,
        )

        # (BM, BK) @ (BK, BN) -> (BM, BN)
        # acc += tl.dot(a, b)
        acc += tl.dot(a, b, input_precision="ieee")

    # 6. Final output tile store 
    out = rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    tl.store(C + out, acc, mask)



def main():

    M, N, K = 2048, 2048, 2048
    # BK = 32
    # BK = 64
    # BK = 128

    torch.manual_seed(0)

    A = torch.randn((M, K), device="cuda", dtype=torch.float32)
    B = torch.randn((K, N), device="cuda", dtype=torch.float32)

    expected = A @ B

    # Compare (BM, BN, BK) configurations
    configs = [
        (64, 128, 32),
        (64, 128, 64),
        (64, 128, 128),
    ]

    results = {}

    # Compare two tile configurations
    # for BM, BN in [(32, 32), (64, 64)]:
    # for BM, BN in [(64, 64)]:
    # for BM, BN in [(32, 64), (64, 32), (64, 64), (64, 128), (128, 64)]:
    # for BM, BN in [(64, 64),(64, 128), (64, 256)]:
    # for BM, BN in [(32, 128), (64, 128), (128, 128)]:
    # for BM, BN in [(64, 128)]:

    for BM, BN, BK in configs:

        C = torch.empty((M, N), device="cuda", dtype=torch.float32)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

        def run_kernel():
            matmul_kernel[grid](A, B, C,  M, N, K,  BM, BN, BK, num_warps=4, num_stages=2)

        # First launch compiles the kernel; synchronize before benchmarking
        run_kernel()
        torch.cuda.synchronize()

         # Verify correctness
        correct = torch.allclose(C, expected, atol=1e-2, rtol=1e-2)

        max_error = (C - expected).abs().max().item()

        # Measure kernel latency in milliseconds
        # latency_ms = triton.testing.do_bench(run_kernel, warmup=25, rep=50)
        latencies = [] 
        for _ in range(5):
            latency = triton.testing.do_bench(
                run_kernel, warmup=25, rep=100
            )
            latencies.append(latency)

        latencies.sort()
        latency_ms = latencies[len(latencies) // 2]


        print("All runs:", [round(x, 4) for x in latencies])
        print(f"Median latency: {latency_ms:.4f} ms")

        results[(BM, BN, BK)] = latency_ms

        print(f"\nTile size: {BM} x {BN}")
        print(f"Grid: {grid}")
        print(f"Correct: {correct}")
        print(f"Max absolute error: {max_error:.8f}")
        print(f"Kernel latency: {latency_ms:.4f} ms")



    # # Compare performance
    # time_32 = results[(32, 32)]
    # time_64 = results[(64, 64)]

    # print("\n========== BENCHMARK SUMMARY ==========")
    # print(f"32x32 tile: {time_32:.4f} ms")
    # print(f"64x64 tile: {time_64:.4f} ms")

    # if time_32 < time_64:
    #     print(f"32x32 is {time_64 / time_32:.2f}x faster")
    # elif time_64 < time_32:
    #     print(f"64x64 is {time_32 / time_64:.2f}x faster")
    # else:
    #     print("Both configurations have equal measured latency")



    # Compare performance
    print("\n========== BENCHMARK SUMMARY ==========")

    for (BM, BN, BK), latency in results.items():
        print(f"BM={BM}, BN={BN}, BK={BK}: {latency:.4f} ms")

    # Find the fastest configuration
    best_config = min(results, key=results.get)
    best_time = results[best_config]

    print("\n========== BEST CONFIGURATION ==========")
    print(f"Best tile: {best_config[0]}x{best_config[1]}")
    print(f"Best latency: {best_time:.4f} ms")

    # Compare every configuration against the fastest
    print("\n========== SPEED COMPARISON ==========")

    for (BM, BN, BK), latency in results.items():
        if (BM, BN, BK) == best_config:
            print(f"BM={BM}, BN={BN}, BK={BK}: Fastest")
        else:
            print(
                f"BM={BM}, BN={BN}, BK={BK}: "
                f"{latency / best_time:.2f}x slower than best"
            )


if __name__ == "__main__":
    main()



# Tile size: 32 x 32
# Grid: (64, 64)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 10.1547 ms

# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.3622 ms

# ========== BENCHMARK SUMMARY ==========
# 32x32 tile: 10.1547 ms
# 64x64 tile: 5.3622 ms
# 64x64 is 1.89x faster

# =============================================

# Tile size: 32 x 32
# Grid: (64, 64)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 10.3735 ms

# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.6320 ms

# ========== BENCHMARK SUMMARY ==========
# 32x32 tile: 10.3735 ms
# 64x64 tile: 5.6320 ms
# 64x64 is 1.84x faster


# =============================================
# when num_stages = 2

# Tile size: 32 x 32
# Grid: (64, 64)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 10.3718 ms

# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 6.3504 ms

# ========== BENCHMARK SUMMARY ==========
# 32x32 tile: 10.3718 ms
# 64x64 tile: 6.3504 ms
# 64x64 is 1.63x faster




# =============================================

# when fixed BM=64,BN=64


# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.6100 ms


# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 6.1893 ms


# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 6.8837 ms



# =============================================

# BK=32 fixed  num_stages=1 and 2

# when num_stages=1
# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 6.1508 ms


# when num_stages = 2
# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.6117 ms



# Abhi tak ka best configuration
# BM × BN  64 × 64
# BK       32

# num_stages = 2

# Latency = 5.6117 ms


# =============================================

# num_warps=4 and num_warps=8

# num_warps=4
# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.5439 ms

# num_warps=8
# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.5613 ms

# num_warps=16
# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 6.7486 ms


# num_warps=32
# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 11.4835 ms



# =============================================

# Tile size: 32 x 64
# Grid: (64, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.9433 ms

# Tile size: 64 x 32
# Grid: (32, 64)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 8.9275 ms

# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.4794 ms

# Tile size: 64 x 128
# Grid: (32, 16)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 3.8694 ms

# Tile size: 128 x 64
# Grid: (16, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.5789 ms

# ========== BENCHMARK SUMMARY ==========
# 32x64 tile: 5.9433 ms
# 64x32 tile: 8.9275 ms
# 64x64 tile: 5.4794 ms
# 64x128 tile: 3.8694 ms
# 128x64 tile: 5.5789 ms

# ========== BEST CONFIGURATION ==========
# Best tile: 64x128
# Best latency: 3.8694 ms

# ========== SPEED COMPARISON ==========
# 32x64: 1.54x slower than best
# 64x32: 2.31x slower than best
# 64x64: 1.42x slower than best
# 64x128: Fastest
# 128x64: 1.44x slower than best



# =============================================
# BM=64 fix

# Tile size: 64 x 64
# Grid: (32, 32)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 5.6276 ms

# Tile size: 64 x 128
# Grid: (32, 16)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 3.8306 ms

# Tile size: 64 x 256
# Grid: (32, 8)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 4.1649 ms

# ========== BENCHMARK SUMMARY ==========
# 64x64 tile: 5.6276 ms
# 64x128 tile: 3.8306 ms
# 64x256 tile: 4.1649 ms

# ========== BEST CONFIGURATION ==========
# Best tile: 64x128
# Best latency: 3.8306 ms

# ========== SPEED COMPARISON ==========
# 64x64: 1.47x slower than best
# 64x128: Fastest
# 64x256: 1.09x slower than best


# ========================================
# Abhi tak ka best configuration
# BM × BN × BK = 64 × 128 × 32
# num_warps = 4
# num_stages = 2
# Best measured latency = 3.8306 ms



# =============================================
# BN=128 fix

# Tile size: 32 x 128
# Grid: (64, 16)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 4.4099 ms

# Tile size: 64 x 128
# Grid: (32, 16)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 3.8053 ms

# Tile size: 128 x 128
# Grid: (16, 16)
# Correct: True
# Max absolute error: 0.00051880
# Kernel latency: 4.0831 ms

# ========== BENCHMARK SUMMARY ==========
# 32x128 tile: 4.4099 ms
# 64x128 tile: 3.8053 ms
# 128x128 tile: 4.0831 ms

# ========== BEST CONFIGURATION ==========
# Best tile: 64x128
# Best latency: 3.8053 ms

# ========== SPEED COMPARISON ==========
# 32x128: 1.16x slower than best
# 64x128: Fastest
# 128x128: 1.07x slower than best

# ========================================
# Abhi tak ka best configuration
# BM × BN × BK = 64 × 128 × 32
# num_warps = 4
# num_stages = 2
# Best measured latency = 3.8053 ms




# ✅ Abhi tak ka best configuration find kiya: BM=64, BN=128, BK=32 — 3.7645 ms.
# num_warps = 4
# num_stages = 2