import torch
import triton
import triton.language as tl

assert torch.cuda.is_available()

device = "cuda"


@triton.jit
def add_basic(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    output = x + 1

    tl.store(output_ptr + offsets, output, mask=mask)


def basic(x):

    output = torch.empty_like(x)

    n_elements = x.numel()
    BLOCK_SIZE = 1024

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    add_basic[grid](x, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return output


@triton.jit
def add_max_contiguous(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    offsets = tl.max_contiguous(offsets, BLOCK_SIZE)

    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    output = x + 1

    tl.store(output_ptr + offsets, output, mask=mask)


def max_contiguous(x):

    output = torch.empty_like(x)

    n_elements = x.numel()
    BLOCK_SIZE = 1024

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    add_max_contiguous[grid](x, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return output


N = 10_000_000

x = torch.randn(N, device=device)

out_basic = basic(x)
out_max = max_contiguous(x)

print(
    "Basic diff:",
    torch.max(torch.abs(out_basic - (x + 1))).item()
)

print(
    "Max contiguous diff:",
    torch.max(torch.abs(out_max - (x + 1))).item()
)

#benchmark

# Warmup
for _ in range(20):
    basic(x)
    max_contiguous(x)

torch.cuda.synchronize()

# Basic
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()

for _ in range(100):
    basic(x)

end.record()

torch.cuda.synchronize()

basic_time = start.elapsed_time(end) / 100


# max_contiguous
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()

for _ in range(100):
    max_contiguous(x)

end.record()

torch.cuda.synchronize()

max_contiguous_time = start.elapsed_time(end) / 100


print(f"Basic:          {basic_time:.6f} ms")
print(f"max_contiguous: {max_contiguous_time:.6f} ms")

if basic_time > max_contiguous_time:
    print(f"Speedup: {basic_time / max_contiguous_time:.3f}x")
else:
    print(f"Slowdown: {max_contiguous_time / basic_time:.3f}x")