import torch
import triton
import triton.language as tl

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
    # M, N, K = 8, 8, 8
    # BM, BN, BK = 4, 4, 8

    # M, N, K = 1024, 1024, 1024
    # BM, BN, BK = 32, 32, 32

    M, N, K = 2048, 2048, 2048
    BM, BN, BK = 64, 64, 32

    torch.manual_seed(0)

    A = torch.randn((M, K), device="cuda", dtype=torch.float32)
    B = torch.randn((K, N), device="cuda", dtype=torch.float32)
    C = torch.empty((M, N), device="cuda", dtype=torch.float32)

    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    print(f"Grid Shape (Number of Tiles): {grid}\n")

    matmul_kernel[grid](A, B, C,  M, N, K,  BM, BN, BK, num_warps=4)

    # PyTorch reference
    expected = A @ B

    torch.allclose(C, expected, atol=1e-2, rtol=1e-2)

    diff = torch.abs(C - expected)

    print("Max error:", diff.max().item())
    print("Mean error:", diff.mean().item())
    print("Reference max:", expected.abs().max().item())

    print("Grid Shape (Number of Tiles):", grid)
    print("Correct:", torch.allclose(C, A @ B, atol=1e-2, rtol=1e-2))
    print("Max absolute error:", torch.max(torch.abs(C - A @ B)).item())
    print("Output shape:", tuple(C.shape))
    print("First 5x5 output:\n", C[:5, :5])

    # print(C)
    # print("Tile (0,0) [Top-Left]:\n", C[0:4, 0:4].cpu())
    # print("Tile (0,1) [Top-Right]:\n", C[0:4, 4:8].cpu())
    # print("Tile (1,0) [Bottom-Left]:\n", C[4:8, 0:4].cpu())
    # print("Tile (1,1) [Bottom-Right]:\n", C[4:8, 4:8].cpu())


if __name__ == "__main__":
    main()


# PS D:\deep learning\research_paper\GPU> ncu --set basic --kernel-name-base function --kernel-name "matmul_kernel" -o matmul_1024_profile python .\3.Matrix_Operations\2.matrix_multiplication.py
# ==PROF== Connected to process 22468 (C:\Users\kumar\AppData\Local\Programs\Python\Python312\python.exe)
# Grid Shape (Number of Tiles): (32, 32)

# ==PROF== Profiling "matmul_kernel": 0%....50%....100% - 8 passes
# Grid Shape (Number of Tiles): (32, 32)
# Correct: False
# Max absolute error: 0.1265869140625
# Output shape: (1024, 1024)
# First 5x5 output:
#  tensor([[  0.2416,  20.9877,  19.9491, -11.7381,  68.5319],
#         [-31.8747, -17.7493,   2.5577,  20.5480, -37.5267],
#         [ 26.8695,   2.2296,   2.9134,  58.3828, -20.6328],
#         [-63.3554,  -7.3281, -10.4246,  67.9652,  50.0892],
#         [ 58.7111, -11.1714,  20.0251,   1.7416, -55.0451]], device='cuda:0')
# ==PROF== Disconnected from process 22468
# ==PROF== Report: D:\deep learning\research_paper\GPU\matmul_1024_profile.ncu-rep
# PS D:\deep learning\research_paper\GPU>



# PS D:\deep learning\research_paper\GPU> ncu --set basic --kernel-name-base function --kernel-name "matmul_kernel" -o matmul_2048_profile python .\3.Matrix_Operations\2.matrix_multiplication.py
# ==PROF== Connected to process 12408 (C:\Users\kumar\AppData\Local\Programs\Python\Python312\python.exe)
# Grid Shape (Number of Tiles): (64, 64)

# ==PROF== Profiling "matmul_kernel": 0%....50%....100% - 8 passes
# Max error: 0.000518798828125
# Mean error: 2.3861754016252235e-05
# Reference max: 267.94158935546875
# Grid Shape (Number of Tiles): (64, 64)
# Correct: True
# Max absolute error: 0.000518798828125
# Output shape: (2048, 2048)
# First 5x5 output:
#  tensor([[ -15.3521,   77.9741,   47.8682,  -91.2934,   54.3145],
#         [  35.8163,  -38.5256,   18.9082,  -58.9297,   54.5788],
#         [ -14.7415,  -28.9047,   19.4167,   78.1091,   32.8326],
#         [ -22.6760,   54.4126,   29.7895,    7.3478, -101.0763],
#         [ 125.8197,    2.5506,   30.9950,  -26.5012,   44.2681]],
#        device='cuda:0')
# ==PROF== Disconnected from process 12408
# ==PROF== Report: D:\deep learning\research_paper\GPU\matmul_2048_profile.ncu-rep
# PS D:\deep learning\research_paper\GPU> ncu --set basic -o matmul_2048_profile python .\3.Matrix_Operations\2.matrix_multiplication.py
# ==ERROR== File matmul_2048_profile.ncu-rep already exists. Use '-f' for overwriting the file.
# PS D:\deep learning\research_paper\GPU> ncu --set basic -o matmul_2048_profile python .\3.Matrix_Operations\2.matrix_multiplication.py
# ==PROF== Connected to process 7404 (C:\Users\kumar\AppData\Local\Programs\Python\Python312\python.exe)
# ==PROF== Profiling "distribution_elementwise_grid..." - 0: 0%....50%....100% - 8 passes
# ==PROF== Profiling "distribution_elementwise_grid..." - 1: 0%....50%....100% - 8 passes
# Grid Shape (Number of Tiles): (64, 64)

# ==PROF== Profiling "matmul_kernel" - 2: 0%....50%....100% - 8 passes
# ==PROF== Profiling "ampere_sgemm_128x128_nn" - 3: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 4: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 5: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 6: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 7: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 8: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 9: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 10: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 11: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 12: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 13: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 14: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 15: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 16: 0%....50%....100% - 8 passes
# ==PROF== Profiling "reduce_kernel" - 17: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 18: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 19: 0%....50%....100% - 8 passes
# ==PROF== Profiling "reduce_kernel" - 20: 0%....50%....100% - 8 passes
# Max error: 0.000518798828125
# ==PROF== Profiling "reduce_kernel" - 21: 0%....50%....100% - 8 passes
# Mean error: 2.3861754016252235e-05
# ==PROF== Profiling "vectorized_elementwise_kernel" - 22: 0%....50%....100% - 8 passes
# ==PROF== Profiling "reduce_kernel" - 23: 0%....50%....100% - 8 passes
# Reference max: 267.94158935546875
# Grid Shape (Number of Tiles): (64, 64)
# ==PROF== Profiling "ampere_sgemm_128x128_nn" - 24: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 25: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 26: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 27: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 28: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 29: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 30: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 31: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 32: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 33: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 34: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 35: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 36: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 37: 0%....50%....100% - 8 passes
# ==PROF== Profiling "reduce_kernel" - 38: 0%....50%....100% - 8 passes
# Correct: True
# ==PROF== Profiling "ampere_sgemm_128x128_nn" - 39: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 40: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 41: 0%....50%....100% - 8 passes
# ==PROF== Profiling "reduce_kernel" - 42: 0%....50%....100% - 8 passes
# Max absolute error: 0.000518798828125
# Output shape: (2048, 2048)
# First 5x5 output:
# ==PROF== Profiling "elementwise_kernel" - 43: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 44: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 45: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 46: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 47: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 48: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 49: 0%....50%....100% - 8 passes
# ==PROF== Profiling "DeviceReduceSingleTileKernel" - 50: 0%....50%....100% - 8 passes
# ==PROF== Profiling "DeviceCompactInitKernel" - 51: 0%....50%....100% - 8 passes
# ==PROF== Profiling "DeviceSelectSweepKernel" - 52: 0%....50%....100% - 8 passes
# ==PROF== Profiling "index_elementwise_kernel" - 53: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 54: 0%....50%....100% - 8 passes
# ==PROF== Profiling "unrolled_elementwise_kernel" - 55: 0%....50%....100% - 8 passes
# ==PROF== Profiling "reduce_kernel" - 56: 0%....50%....100% - 8 passes
# ==PROF== Profiling "reduce_kernel" - 57: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 58: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 59: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 60: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 61: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 62: 0%....50%....100% - 8 passes
# ==PROF== Profiling "vectorized_elementwise_kernel" - 63: 0%....50%....100% - 8 passes
#  tensor([[ -15.3521,   77.9741,   47.8682,  -91.2934,   54.3145],
#         [  35.8163,  -38.5256,   18.9082,  -58.9297,   54.5788],
#         [ -14.7415,  -28.9047,   19.4167,   78.1091,   32.8326],
#         [ -22.6760,   54.4126,   29.7895,    7.3478, -101.0763],
#         [ 125.8197,    2.5506,   30.9950,  -26.5012,   44.2681]],
#        device='cuda:0')
# ==PROF== Disconnected from process 7404
# ==PROF== Report: D:\deep learning\research_paper\GPU\matmul_2048_profile.ncu-rep
# PS D:\deep learning\research_paper\GPU>