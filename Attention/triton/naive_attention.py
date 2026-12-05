import torch
import triton
import triton.language as tl
import torch.nn.functional as F
import math

@triton.jit
def naive_attention_kernel(Q, K, V, O, H:tl.constexpr, N: tl.constexpr, D: tl.constexpr, 
                           SCALE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):

    # One program handles one query token
    pid = tl.program_id(0)
    # tl.device_print("PID:", pid)
    # pid (127, 0, 0): Triton program ID   Grid 3D format, our grid 1D so that other are 0s
    # PID: 127: actual program ID 

    # This code is for converting a 1D program ID (pid) into a batch, head, and sequence index.
    q_idx = pid % N
    head_idx = (pid // N) % H
    batch_idx = pid // (H * N)

    # if pid == 0:
    #     tl.device_print("q_idx:", q_idx)

    # base means the starting memory offset of the current batch-head in the Q/K/V tensor.
    base = (batch_idx + head_idx) * N * D
    # tl.device_print("base:", base)

    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    # Load one query vector
    q = tl.load(Q + base + q_idx * D + offs_d, mask=offs_d < D, other=0.0)

    # Load all keys
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=(offs_n[:, None] < N) & (offs_d[None, :] < D), other=0.0)

    # QK^T
    scores = tl.sum(q[None, :] * k, axis=1)
    scores = scores * SCALE

    # if pid == 0:
    #     tl.device_print("q[None, :]", q[None, :])

    # Causal mask: block future tokens
    scores = tl.where(offs_n <= q_idx, scores, float("-inf"))
    # tl.where(condition, value_if_true, value_if_false)

    # Softmax
    probs = tl.softmax(scores)

    # Load values
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=(offs_n[:, None] < N) & (offs_d[None, :] < D), other=0.0)

    # Weighted sum of V
    output = tl.sum(probs[:, None] * v, axis=0)

    # Store output
    tl.store(O + base + q_idx * D + offs_d, output, mask=offs_d < D)



def triton_attention(q, k, v):

    B, H, N, D = q.shape

    output = torch.empty_like(q)

    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_D = triton.next_power_of_2(D)

    grid = (B * H * N,)

    naive_attention_kernel[grid](q, k, v, output, H, N, D, 1.0 / math.sqrt(D), BLOCK_N, BLOCK_D, num_warps=4)

    return output


# ============================
# Correctness test
# ============================

if __name__ == "__main__":

    DEVICE = "cuda"

    B, H, N, D = 1, 1, 128, 64

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    q = torch.randn(B, H, N, D, device=DEVICE)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    with torch.inference_mode():

        pytorch_output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True
        )

        triton_output = triton_attention(q, k, v)

        torch.cuda.synchronize()

        max_error = (pytorch_output - triton_output).abs().max().item()

        print("\n========== CORRECTNESS ==========")
        print("PyTorch shape:", pytorch_output.shape)
        print("Triton shape:", triton_output.shape)
        print("Maximum error:", max_error)

        print("Allclose:", torch.allclose(pytorch_output, triton_output, rtol=1e-4, atol=1e-5))



# ========== CORRECTNESS ==========
# PyTorch shape: torch.Size([1, 1, 128, 64])
# Triton shape: torch.Size([1, 1, 128, 64])
# Maximum error: 1.1324882507324219e-06
# Allclose: True