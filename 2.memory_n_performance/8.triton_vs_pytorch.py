import statistics
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)

    result = x + y

    tl.store(out_ptr + offsets, result, mask=mask)


def benchmark(fn, trials=15, iterations=100):
    # Warm-up
    for _ in range(30):
        fn()


    torch.cuda.synchronize()
    timings = []

    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(iterations):
            fn()

        end.record()
        torch.cuda.synchronize()

        timings.append(start.elapsed_time(end) / iterations)

    return statistics.median(timings)


def main():
    assert torch.cuda.is_available()

    n = 1_000_000
    block_size = 256

    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    out_triton = torch.empty_like(x)
    out_torch = torch.empty_like(x)

    grid = (triton.cdiv(n, block_size),)

    def run_triton():
        add_kernel[grid](x, y, out_triton, n, BLOCK_SIZE=block_size, num_warps=4)

    def run_pytorch():
        torch.add(x, y, out=out_torch)

    # Warm both implementations before measuring
    for _ in range(30):
        run_triton()
        run_pytorch()


    torch.cuda.synchronize()

    # Alternate benchmark order to reduce order bias
    triton_times = []
    pytorch_times = []

    for _ in range(15):
        triton_times.append(benchmark(run_triton, trials=3, iterations=100))
        pytorch_times.append(benchmark(run_pytorch, trials=3, iterations=100))

    triton_ms = statistics.median(triton_times)
    pytorch_ms = statistics.median(pytorch_times)


    print("GPU:", torch.cuda.get_device_name())
    print(f"Elements: {n:,}")
    print(f"Triton median:  {triton_ms:.5f} ms")
    print(f"PyTorch median: {pytorch_ms:.5f} ms")

    if triton_ms < pytorch_ms:
        print(f"Triton is {pytorch_ms / triton_ms:.3f}x faster in this test")
    else:
        print(f"PyTorch is {triton_ms / pytorch_ms:.3f}x faster in this test")

    print("Triton correct:", torch.allclose(out_triton, x + y))
    print("PyTorch correct:", torch.allclose(out_torch, x + y))


if __name__ == "__main__":
    main()


# GPU: NVIDIA GeForce RTX 2050
# Elements: 1,000,000
# Triton median:  0.11655 ms
# PyTorch median: 0.11594 ms
# PyTorch is 1.005x faster in this test
# Triton correct: True
# PyTorch correct: True