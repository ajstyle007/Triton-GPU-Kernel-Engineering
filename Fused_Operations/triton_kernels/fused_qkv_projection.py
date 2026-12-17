import torch
import triton
import triton.language as tl


# ============================================================
# FUSED QKV PROJECTION KERNEL
# ============================================================
# Input:
#   X = [M, K]       Flattened input (B*S, D)
#   W = [K, N]       Combined QKV weights (D, 3*D)
#
# Output:
#   Y = [M, N]       Combined QKV output (B*S, 3*D)
#
# Mathematical operation:
#   Y = X @ W

#
# Ye ek tiled GEMM kernel hai.
# ============================================================

@triton.jit
def fused_qkv_kernel(
    X, W, Y,

    # Matrix dimensions
    M: tl.constexpr,  # X ki total rows = B * S
    N: tl.constexpr,  # Output columns = 3 * D
    K: tl.constexpr,  # Input features = D

    # Tile dimensions: ek program kitna data process karega
    BLOCK_M: tl.constexpr,  # Rows per tile
    BLOCK_N: tl.constexpr,  # Columns per tile
    BLOCK_K: tl.constexpr,  # K dimension ka tile size
):

    # --------------------------------------------------------
    # 1. Program ID
    # --------------------------------------------------------
    # Triton matrix ko multiple tiles mein divide karta hai.
    # Har program ek output tile calculate karta hai.

    pid_m = tl.program_id(0)  # Current row tile ka index
    pid_n = tl.program_id(1)  # Current column tile ka index


    # --------------------------------------------------------
    # 2. Tile ke row aur column indices
    # --------------------------------------------------------

    # Current tile ki actual row positions
    # Example: BLOCK_M=32, pid_m=0 -> rows 0 to 31
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    # Current tile ki actual column positions
    # Example: BLOCK_N=64, pid_n=0 -> cols 0 to 63
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)


    # K dimension ke indices
    # Ye input aur weight matrices ke common dimension ko
    # chunks mein process karne ke kaam aate hain.
    ks = tl.arange(0, BLOCK_K)


    # --------------------------------------------------------
    # 3. Accumulator initialize karna
    # --------------------------------------------------------
    # Matrix multiplication ke partial results yahan add honge.
    # Shape: [BLOCK_M, BLOCK_N]
    # FP32 use kar rahe hain accumulation ke liye.

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # --------------------------------------------------------
    # 4. K dimension par loop
    # --------------------------------------------------------
    # Full K dimension ek baar mein process nahi karte.
    # BLOCK_K ke chunks mein process karte hain.
    #
    # Example:
    # K=128, BLOCK_K=32
    # Total 4 iterations hongi.

    for k in range(tl.cdiv(K, BLOCK_K)):

        # Current iteration ke K indices
        k_idx = k * BLOCK_K + ks


        # ----------------------------------------------------
        # 5. Input matrix X se tile load karna
        # ----------------------------------------------------
        # X ka selected block load kar rahe hain.
        #
        # rows[:, None] -> row dimension
        # k_idx[None,:] -> K dimension
        #
        # Result shape: [BLOCK_M, BLOCK_K]

        x = tl.load(
            X + rows[:, None] * K + k_idx[None, :],

            # Boundary check:
            # Matrix ke bahar ka data load nahi karna.
            mask=(rows[:, None] < M) & (k_idx[None, :] < K),

            # Invalid positions ko zero treat karna.
            other=0.0,
        )


        # ----------------------------------------------------
        # 6. Weight matrix W se tile load karna
        # ----------------------------------------------------
        # W ka selected block load kar rahe hain.
        #
        # Result shape: [BLOCK_K, BLOCK_N]

        w = tl.load(
            W + k_idx[:, None] * N + cols[None, :],

            # Boundary check
            mask=(k_idx[:, None] < K) & (cols[None, :] < N),

            other=0.0,
        )


        # ----------------------------------------------------
        # 7. Matrix multiplication
        # ----------------------------------------------------
        # x shape: [BLOCK_M, BLOCK_K]
        # w shape: [BLOCK_K, BLOCK_N]
        #
        # Multiplication result:
        # [BLOCK_M, BLOCK_N]
        #
        # Har K chunk ka result accumulator mein add hota hai.

        acc += tl.dot(x, w, input_precision="ieee")


    # --------------------------------------------------------
    # 8. Final output store karna
    # --------------------------------------------------------
    # Saare K chunks process hone ke baad
    # accumulator mein complete output tile available hai.
    #
    # Isko global output matrix Y mein store karte hain.

    tl.store(
        Y + rows[:, None] * N + cols[None, :],

        acc,

        # Output matrix ke bahar write nahi karna.
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


# ============================================================
# PYTHON WRAPPER
# ============================================================
# Ye function input prepare karta hai,
# Triton kernel launch karta hai aur output return karta hai.
# ============================================================

def fused_qkv_projection(x, w_qkv):

    """
    x:      [B, S, D]
    w_qkv:  [D, 3*D]
    output: [B, S, 3*D]
    """

    # Input dimensions
    B, S, D = x.shape


    # --------------------------------------------------------
    # 1. Input validation
    # --------------------------------------------------------

    # Combined weight matrix ka shape correct hona chahiye.
    assert w_qkv.shape == (D, 3 * D)

    # Dono tensors GPU par hone chahiye.
    assert x.is_cuda and w_qkv.is_cuda

    # Abhi kernel sirf FP32 support karta hai.
    assert x.dtype == torch.float32
    assert w_qkv.dtype == torch.float32

    # Memory layout contiguous hona chahiye.
    assert x.is_contiguous() and w_qkv.is_contiguous()


    # --------------------------------------------------------
    # 2. Matrix dimensions calculate karna
    # --------------------------------------------------------

    # Batch aur sequence dimensions ko combine kar rahe hain.
    # [B, S, D] -> [B*S, D]
    M = B * S

    # Q, K, V ke combined output features
    N = 3 * D

    # Matrix multiplication ka common dimension
    K = D


    # --------------------------------------------------------
    # 3. Input ko 2D matrix mein convert karna
    # --------------------------------------------------------

    # [B, S, D] -> [M, K]
    # Contiguous tensor hone ki wajah se view possible hai.
    x_2d = x.view(M, K)


    # Output ke liye GPU memory allocate karna.
    # Shape: [M, N]
    output = torch.empty(
        (M, N),
        device=x.device,
        dtype=x.dtype,
    )


    # --------------------------------------------------------
    # 4. Tile configuration
    # --------------------------------------------------------

    # Har Triton program 32 rows process karega.
    BLOCK_M = 32

    # Har Triton program 64 output columns process karega.
    BLOCK_N = 64

    # K dimension ko 32 elements ke chunks mein process karega.
    BLOCK_K = 32


    # --------------------------------------------------------
    # 5. Grid configuration
    # --------------------------------------------------------

    # Total row tiles kitne honge?
    # Total column tiles kitne honge?
    #
    # Example:
    # M=128, BLOCK_M=32 -> 4 row tiles
    # N=384, BLOCK_N=64 -> 6 column tiles
    #
    # Total programs = 4 * 6 = 24

    grid = (
        triton.cdiv(M, BLOCK_M),
        triton.cdiv(N, BLOCK_N),
    )


    # --------------------------------------------------------
    # 6. Triton kernel launch
    # --------------------------------------------------------

    fused_qkv_kernel[grid](
        x_2d,
        w_qkv,
        output,

        M, N, K,

        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
    )


    # --------------------------------------------------------
    # 7. Original 3D shape mein output return karna
    # --------------------------------------------------------

    # [M, 3*D] -> [B, S, 3*D]
    return output.view(B, S, 3 * D)
