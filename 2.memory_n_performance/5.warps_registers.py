# In this experiment we will keep num_warps = 4 aur num_warps = 8 and compare them.
# BLOCK_SIZE = 256 will be same, So that at one time only one variable will change.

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

    print("GPU:", torch.cuda.get_device_name())
    print("-" * 65)

    for num_warps in [4, 8]:
        grid = (triton.cdiv(n, block_size),)
        print(num_warps)

        compiled = add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size, num_warps=num_warps)

        torch.cuda.synchronize()

        # Warm-up
        for _ in range(10):
            add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size, num_warps=num_warps)

            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()

            for _ in range(100):
                add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size, num_warps=num_warps)

            end.record()
            torch.cuda.synchronize()


            time_ms = start.elapsed_time(end) / 100

            print(f"\nnum_warps: {num_warps}")
            print(f"Registers/thread: {compiled.n_regs}")
            print(f"Shared memory: {compiled.metadata.shared} bytes")
            print(f"Average time: {time_ms:.5f} ms")
            print("Correctness:", torch.allclose(out, x + y))


if __name__ == "__main__":
    main()



# GPU: NVIDIA GeForce RTX 2050
# -----------------------------------------------------------------
# 4

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11847 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11692 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11719 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11669 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11680 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11671 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11685 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11655 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11682 ms
# Correctness: True

# num_warps: 4
# Registers/thread: 14
# Shared memory: 0 bytes
# Average time: 0.11723 ms
# Correctness: True
# 8

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11789 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11792 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11776 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11804 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11796 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11830 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11784 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11867 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11791 ms
# Correctness: True

# num_warps: 8
# Registers/thread: 12
# Shared memory: 0 bytes
# Average time: 0.11824 ms
# Correctness: True
