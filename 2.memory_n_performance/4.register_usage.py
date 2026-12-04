# 1. GPU registers kya hote hain?
# Registers GPU compute units ke andar available bahut fast, limited storage hain. 
# Threads inka use calculations ke beech temporary values rakhne ke liye karte hain.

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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available")

    n = 1_000_000
    block_size = 256

    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)

    grid = (triton.cdiv(n, block_size),)

    # Launch once so Triton compiles the kernel
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size, num_warps=4)

    torch.cuda.synchronize()

    # Inspect compiler metadata for the compiled specialization
    compiled = add_kernel[(grid)](x, y, out, n, BLOCK_SIZE=block_size, num_warps=4)

    print("GPU:", torch.cuda.get_device_name())
    print("BLOCK_SIZE:", block_size)
    print("num_warps:", 4)

    print("\nCompiled kernel metadata:")
    print("Registers per thread:", compiled.n_regs)
    print("Shared memory (bytes):", compiled.metadata.shared)

    print("\nCorrectness:", torch.allclose(out, x + y))

if __name__ == "__main__":
    main()