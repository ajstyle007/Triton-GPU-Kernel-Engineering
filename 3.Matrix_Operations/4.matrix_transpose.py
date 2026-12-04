import torch

A = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
], device="cuda")

B = A.T

print("Original:")
print(A)

print("Transposed:")
print(B)

print("Original shape:", A.shape)
print("Transposed shape:", B.shape)


import triton
import triton.language as tl

@triton.jit
def transpose_kernel(input_ptr, output_ptr, M: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask = offsets < M * N

    rows = offsets // N
    cols = offsets % N

    x = tl.load(input_ptr + rows * N + cols, mask=mask)

    tl.store(output_ptr + cols * M + rows, x, mask=mask)



@triton.jit
def transpose_tiled_kernel(input_ptr, output_ptr, M: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):

    # 1. Identify tile position
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 2. Generate row and column indices
    rows = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cols = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # 3. Calculate input offsets
    input_offsets = rows[:, None] * N + cols[None, :]

    # 4. Calculate output offsets (transposed)
    output_offsets = cols[:, None] * M + rows[None, :]

    # 5. Create mask
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    # 6. Load input tile
    x = tl.load(input_ptr + input_offsets, mask=mask)

    # 7. Store transposed tile
    tl.store(output_ptr + output_offsets, tl.trans(x), mask=tl.trans(mask))


def main():

    # M, N = A.shape
    M, N = 1024, 256

    # B = torch.empty((N, M), device="cuda", dtype=A.dtype)
    A = torch.randn((M, N), device="cuda", dtype=torch.float32)
    B = torch.empty((N, M), device="cuda", dtype=A.dtype)

    # BLOCK_SIZE = 128
    BLOCK_SIZE = 32

    # grid = (triton.cdiv(M * N, BLOCK_SIZE),)
    grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
    print("Grid", grid)

    # transpose_kernel[grid](A, B, M, N, BLOCK_SIZE)
    transpose_tiled_kernel[grid](A, B, M, N, BLOCK_SIZE)

    # Triton benchmark
    # triton_ms = triton.testing.do_bench(
    #     lambda: transpose_tiled_kernel[grid](
    #         A, B, M, N, BLOCK_SIZE
    #     )
    # )



    # # PyTorch actual transpose copy
    # pytorch_ms = triton.testing.do_bench(
    #     lambda: A.T.contiguous()
    # )

    # print(f"Triton latency: {triton_ms:.4f} ms")
    # print(f"PyTorch latency: {pytorch_ms:.4f} ms")
    # print(f"Ratio (Triton/PyTorch): {triton_ms / pytorch_ms:.2f}x")

    # print("Triton Transposed:")
    # print(B)

    # print("Output shape:", B.shape)
    # print("Correct:", torch.equal(B, A.T))


    for BLOCK_SIZE in [16, 32, 64]:
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
    
        triton_ms = triton.testing.do_bench(
            lambda: transpose_tiled_kernel[grid](
                A, B, M, N, BLOCK_SIZE
            )
        )

        print(f"BLOCK_SIZE={BLOCK_SIZE}: {triton_ms:.4f} ms")

        # PyTorch actual transpose copy
        pytorch_ms = triton.testing.do_bench(
            lambda: A.T.contiguous()
        )
    
        print(f"Triton latency: {triton_ms:.4f} ms")
        print(f"PyTorch latency: {pytorch_ms:.4f} ms")
        print(f"Ratio (Triton/PyTorch): {triton_ms / pytorch_ms:.2f}x")
    
        print("Triton Transposed:")
        print(B)
    
        print("Output shape:", B.shape)
        print("Correct:", torch.equal(B, A.T))

if __name__ == "__main__":
    main()



#output

# Original:
# tensor([[1, 2, 3],
#         [4, 5, 6]], device='cuda:0')
# Transposed:
# tensor([[1, 4],
#         [2, 5],
#         [3, 6]], device='cuda:0')
# Original shape: torch.Size([2, 3])
# Transposed shape: torch.Size([3, 2])
# Grid (32, 8)
# BLOCK_SIZE=16: 0.0259 ms
# Triton latency: 0.0259 ms
# PyTorch latency: 0.0292 ms
# Ratio (Triton/PyTorch): 0.89x
# Triton Transposed:
# tensor([[-1.3350,  0.6376,  1.1936,  ...,  0.2464, -1.8694, -1.5004],
#         [-0.7477, -1.1222, -0.4563,  ...,  0.8913, -0.3851,  1.3268],
#         [ 1.0220, -1.1811,  0.1265,  ..., -0.2065, -0.1319,  0.4188],
#         ...,
#         [ 0.5182,  0.5860, -1.2780,  ..., -0.8599,  0.8709,  0.8114],
#         [ 0.2080,  0.6595, -0.1093,  ..., -0.8295,  1.2692,  0.8914],
#         [-0.9336,  1.1494,  0.2630,  ...,  0.8566, -0.2125,  0.7496]],
#        device='cuda:0')
# Output shape: torch.Size([256, 1024])
# Correct: True
# BLOCK_SIZE=32: 0.0240 ms
# Triton latency: 0.0240 ms
# PyTorch latency: 0.0291 ms
# Ratio (Triton/PyTorch): 0.82x
# Triton Transposed:
# tensor([[-1.3350,  0.6376,  1.1936,  ...,  0.2464, -1.8694, -1.5004],
#         [-0.7477, -1.1222, -0.4563,  ...,  0.8913, -0.3851,  1.3268],
#         [ 1.0220, -1.1811,  0.1265,  ..., -0.2065, -0.1319,  0.4188],
#         ...,
#         [ 0.5182,  0.5860, -1.2780,  ..., -0.8599,  0.8709,  0.8114],
#         [ 0.2080,  0.6595, -0.1093,  ..., -0.8295,  1.2692,  0.8914],
#         [-0.9336,  1.1494,  0.2630,  ...,  0.8566, -0.2125,  0.7496]],
#        device='cuda:0')
# Output shape: torch.Size([256, 1024])
# Correct: True
# BLOCK_SIZE=64: 0.0234 ms
# Triton latency: 0.0234 ms
# PyTorch latency: 0.0293 ms
# Ratio (Triton/PyTorch): 0.80x
# Triton Transposed:
# tensor([[-1.3350,  0.6376,  1.1936,  ...,  0.2464, -1.8694, -1.5004],
#         [-0.7477, -1.1222, -0.4563,  ...,  0.8913, -0.3851,  1.3268],
#         [ 1.0220, -1.1811,  0.1265,  ..., -0.2065, -0.1319,  0.4188],
#         ...,
#         [ 0.5182,  0.5860, -1.2780,  ..., -0.8599,  0.8709,  0.8114],
#         [ 0.2080,  0.6595, -0.1093,  ..., -0.8295,  1.2692,  0.8914],
#         [-0.9336,  1.1494,  0.2630,  ...,  0.8566, -0.2125,  0.7496]],
#        device='cuda:0')
# Output shape: torch.Size([256, 1024])
# Correct: True

# Best tested: BLOCK_SIZE = 64