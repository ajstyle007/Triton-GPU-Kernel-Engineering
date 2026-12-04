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


def main():
    assert torch.cuda.is_available()

    n = 1_000_000
    block_size = 256

    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)

    grid = (triton.cdiv(n, block_size),)


    def run_kernel():
        add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size, num_warps=4)


    # Compile and warm up
    for _ in range(30):
        run_kernel()

    torch.cuda.synchronize()


    # Multiple independent timing trials
    trials_ms = []
    iterations = 100
    num_trials = 15

    for _ in range(num_trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(iterations):
            run_kernel()

        end.record()
        torch.cuda.synchronize()

        elapsed_ms = start.elapsed_time(end) / iterations
        trials_ms.append(elapsed_ms)


    print("GPU:", torch.cuda.get_device_name())
    print(f"Elements: {n:,}")
    print(f"Trials: {num_trials}, launches per trial: {iterations}")
    print(f"Median: {statistics.median(trials_ms):.5f} ms")
    print(f"Minimum: {min(trials_ms):.5f} ms")
    print(f"Maximum: {max(trials_ms):.5f} ms")
    print(f"Mean: {statistics.mean(trials_ms):.5f} ms")
    print("Correctness:", torch.allclose(out, x + y))


if __name__ == "__main__":
    main()


# GPU: NVIDIA GeForce RTX 2050
# Elements: 1,000,000
# Trials: 15, launches per trial: 100
# Median: 0.11687 ms
# Minimum: 0.11656 ms
# Maximum: 0.11749 ms
# Mean: 0.11691 ms
# Correctness: True