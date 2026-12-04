import torch
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(A, B, C, 
                M: tl.constexpr,
                N: tl.constexpr,
                K: tl.constexpr,
                BM: tl.constexpr,
                BN: tl.constexpr,
                BK: tl.constexpr,
                ):

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)


    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for start_k in range(triton.cdiv(K, BK)):
        k = start_k * BK + ks

        a = tl.load(
            A + rows[:, None] * K + k[None, :],
            mask=(rows[:, None] < M) & (k[None, :] < K),
            other=0,
        )

        b = tl.load(
            B + k[:, None] * N + cols[None, :],
            mask=(k[:, None] < K) & (cols[None, :] < N),
            other=0,
        )

        acc += tl.dot(a, b)


        C_offsets = rows[:, None] * N + cols[None, :]
        mask_c = (rows[:, None] < M) & (cols[None, :] < N)

        tl.store(C + C_offsets, acc, mask=mask_c)


def main():
    import triton.testing

    M, K, N = 512, 512, 512
    A = torch.randn((M, K), device="cuda", dtype=torch.float32)
    B = torch.randn((K, N), device="cuda", dtype=torch.float32)
    C = torch.empty((M, N), device="cuda", dtype=torch.float32)

    BM, BN, BK = 32, 32, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    expected = A @ B

    print("Testing num_stages on RTX GPU\n")

    for stages in [1, 2, 3, 4]:
        compiled = matmul_kernel[grid](
            A, B, C,
            M, N, K, BM, BN, BK,
            num_warps=4,
            num_stages=stages,
        )

        torch.cuda.synchronize()

        correct = torch.allclose(C, expected, atol=1e-1, rtol=1e-1)

        ms = triton.testing.do_bench(lambda: matmul_kernel[grid](
            A, B, C,
            M, N, K, BM, BN, BK,
            num_warps=4,
            num_stages=stages,
        )
        )

        print(
            f"stages={stages} | "
            f"time={ms:.4f} ms | "
            f"correct={correct} | "
            f"registers={compiled.n_regs} | "
            f"shared={compiled.metadata.shared} bytes"
        )

if __name__ == "__main__":
    main()



# Testing num_stages on RTX GPU

# stages=1 | time=0.1266 ms | correct=True | registers=54 | shared=8192 bytes
# stages=2 | time=0.1028 ms | correct=True | registers=52 | shared=12288 bytes
# stages=3 | time=0.0912 ms | correct=True | registers=52 | shared=20480 bytes
# stages=4 | time=0.0972 ms | correct=True | registers=52 | shared=28672 bytes

# Ye actual GPU optimization hai. Tere results se clearly dikh raha hai ki num_stages badalne se performance aur shared-memory usage dono change hue.