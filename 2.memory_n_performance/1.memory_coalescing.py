import torch
import triton
import triton.language as tl

assert torch.cuda.is_available(), "CUDA GPU is not available"

@triton.jit
def contiguous_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    tl.store(out_ptr + offsets, x, mask=mask)


@triton.jit
def strided_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    #read every 2nd input element
    x = tl.load(x_ptr + offsets * 2, mask=mask, other=0)
    tl.store(out_ptr + offsets, x, mask=mask)


def run_contiguous(x):

    n = x.numel()
    out = torch.empty_like(x)

    block_size = 1024
    grid = (triton.cdiv(n, block_size),)

    contiguous_kernel[grid](x, out, n, BLOCK_SIZE=block_size)

    return out

def run_strided(x, n):

    # n = x.numel()
    # out = torch.empty_like(x)
    out = torch.empty(n, device=x.device, dtype=x.dtype)

    block_size = 1024
    grid = (triton.cdiv(n, block_size),)

    strided_kernel[grid](x, out, n, BLOCK_SIZE=block_size)

    return out


def benchmark(fn, warmup=20, iterations=100):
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


def main():

    n = 10_000_000

    #strided kernel needed 2*n input
    x = torch.randn(2 * n, device="cuda", dtype=torch.float32)

    out_contiguous = run_contiguous(x[:n])
    out_strided = run_strided(x, n)

    expected_contiguous = x[:n]
    expected_strided = x[::2][:n]

    print("Contiguous correct:", torch.equal(out_contiguous, expected_contiguous))

    print("Strided correct:", torch.equal(out_strided, expected_strided))

    t_contiguous = benchmark(lambda: run_contiguous(x[:n]))
    t_strided = benchmark(lambda: run_strided(x, n))


    print("\n========== Results ==========")
    print(f"Contiguous: {t_contiguous:.4f} ms")
    print(f"Strided:    {t_strided:.4f} ms")
    print(f"Strided / contiguous: {t_strided / t_contiguous:.3f}x")


if __name__ == "__main__":
    main()