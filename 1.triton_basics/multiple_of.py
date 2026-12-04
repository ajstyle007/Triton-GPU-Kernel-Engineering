import torch
import triton
import triton.language as tl
import numpy as np

assert torch.cuda.is_available()

device = "cuda"

@triton.jit
def add_kernel_basic(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    output = x + y

    tl.store(output_ptr + offsets, output, mask=mask)


@triton.jit
def add_kernel_multiple_of(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    tl.multiple_of(offsets, BLOCK_SIZE)

    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    output = x + y

    tl.store(output_ptr + offsets, output, mask=mask)


def add_basic(x, y):
    output = torch.empty_like(x)

    n_elements = x.numel()
    BLOCK_SIZE = 1024

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    add_kernel_basic[grid](
        x, y, output,
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE
    )

    return output

def add_multiple_of(x, y):

    output = torch.empty_like(x)

    n_elements = x.numel()
    BLOCK_SIZE = 1024

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    add_kernel_multiple_of[grid](x, y, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return output



N = 10_000_000

x = torch.randn(N, device=device, dtype=torch.float32)
y = torch.randn(N, device=device, dtype=torch.float32)

out_basic = add_basic(x, y)
out_multiple = add_multiple_of(x, y)


print("Basic vs PyTorch:",
      torch.max(torch.abs(out_basic - (x + y))).item())

print("multiple_of vs PyTorch:",
      torch.max(torch.abs(out_multiple - (x + y))).item())


# N = 1000
x = torch.randn(N, device=device, dtype=torch.float32)
y = torch.randn(N, device=device, dtype=torch.float32)

# Benchmark
for _ in range(10):
    add_basic(x, y)
    add_multiple_of(x, y)

torch.cuda.synchronize()

# Triton basic
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()

for _ in range(10):
    b = add_basic(x, y)
print("b = ",sum(b))
end.record()

torch.cuda.synchronize()

basic_time = start.elapsed_time(end) / 10


start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)


# Triton multiple_of
start.record()

for _ in range(10):
    a = add_multiple_of(x, y)
print("a = ",sum(a))
end.record()

torch.cuda.synchronize()

multiple_time = start.elapsed_time(end) / 10



# -----------------------------------
# Results
# -----------------------------------

print(f"\nBasic kernel:       {basic_time:.4f} ms")
print(f"multiple_of kernel: {multiple_time:.4f} ms")

if basic_time > multiple_time:
    speedup = basic_time / multiple_time
    print(f"Speedup: {speedup:.3f}x")
else:
    slowdown = multiple_time / basic_time
    print(f"multiple_of is {slowdown:.3f}x slower")
