import torch
import triton
import triton.language as tl


@triton.jit
def demo_kernel(C, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)

    offsets = rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    value = pid_m * 10 + pid_n

    tile = tl.full((BM, BN), value, tl.int32)

    tl.store(offsets + C, tile, mask)


def main():
    M, N = 4, 4
    BM, BN = 2, 2

    C = torch.empty((M, N), device="cuda", dtype=torch.int32)

    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

    demo_kernel[grid](C, M, N, BM, BN, num_warps=4)

    print(C.cpu())

if __name__ == "__main__":
    main()



#Output

# tensor([[ 0,  0,  1,  1],
#         [ 0,  0,  1,  1],
#         [10, 10, 11, 11],
#         [10, 10, 11, 11]], dtype=torch.int32)

# Output ko decode kar
# - 0 = program (0, 0) ka tile
# - 1 = program (0, 1) ka tile
# - 10 = program (1, 0) ka tile
# - 11 = program (1, 1) ka tile