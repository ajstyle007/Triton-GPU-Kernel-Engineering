import torch
import triton
import triton.language as tl

assert torch.cuda.is_available()

device = "cuda"


def add_basic(x, y):
    return x+y

x = torch.randn(10_000_000, device="cuda", dtype=torch.float32)
y = torch.randn(10_000_000, device="cuda", dtype=torch.float32)

out = add_basic(x, y)

print(x.dtype)
print(out.dtype)
print("Element size:", x.element_size(), "bytes")

memory_mb = x.numel() * x.element_size() / (1024**2)

print("Tensor memory:", memory_mb, "MB")

print("="*50)

x = torch.randn(10_000_000, device="cuda", dtype=torch.float16)
y = torch.randn(10_000_000, device="cuda", dtype=torch.float16)

out = add_basic(x, y)

print(x.dtype)
print(out.dtype)
print("Element size:", x.element_size(), "bytes")

memory_mb = x.numel() * x.element_size() / (1024**2)

print("Tensor memory:", memory_mb, "MB")


print("="*50)


@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    output = x + y

    tl.store(output_ptr + offsets, output, mask=mask)

def add(x, y):

    output = torch.empty_like(x)

    n_elements = x.numel()
    BLOCK_SIZE = 1024

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return output

N = 10_000_000
x_fp32 = torch.randn(N, device="cuda", dtype=torch.float32)
y_fp32 = torch.randn(N, device="cuda", dtype=torch.float32)

x_fp16 = torch.randn(N, device="cuda", dtype=torch.float16)
y_fp16 = torch.randn(N, device="cuda", dtype=torch.float16)

x_bf16 = torch.randn(10_000_000, device="cuda", dtype=torch.bfloat16)
y_bf16 = torch.randn(10_000_000, device="cuda", dtype=torch.bfloat16)

out_fp32 = add(x_fp32, y_fp32)
out_fp16 = add(x_fp16, y_fp16)
out_bf16 = add(x_bf16, y_bf16)


print("FP32 max diff:", torch.max(torch.abs(out_fp32 - (x_fp32 + y_fp32))).item())
print("FP16 max diff:", torch.max(torch.abs(out_fp16 - (x_fp16 + y_fp16))).item())

print("=" * 50)

print("BF16 dtype:", x_bf16.dtype)
print("BF16 output:", out_bf16.dtype)
print("BF16 element size:", x_bf16.element_size(), "bytes")
memory_mb = x_bf16.numel() * x_bf16.element_size() / (1024**2)
print("BF16 tensor memory:", memory_mb, "MB")

print("BF16 output sample:", out_bf16[:10])
print("Any NaN:", torch.isnan(out_bf16).any().item())
print("Any Inf:", torch.isinf(out_bf16).any().item())


print("="*50)

for _ in range(20):
    add(x_fp32, y_fp32)
    add(x_fp16, y_fp16)
    add(x_bf16, y_bf16)

torch.cuda.synchronize()

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()

for _ in range(100):
    add(x_fp32, y_fp32)

end.record()

torch.cuda.synchronize()

fp32_time = start.elapsed_time(end) / 100


start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()

for _ in range(100):
    add(x_fp16, y_fp16)

end.record()

torch.cuda.synchronize()

fp16_time = start.elapsed_time(end) / 100



start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()

for _ in range(100):
    add(x_bf16, y_bf16)

end.record()

torch.cuda.synchronize()

bf16_time = start.elapsed_time(end) / 100


print(f"FP32: {fp32_time:.6f} ms")
print(f"FP16: {fp16_time:.6f} ms")
print(f"BF16: {bf16_time:.6f} ms")

print("=" * 50)

print(f"FP16 speedup vs FP32:  {fp32_time / fp16_time:.3f}x")
print(f"BF16 speedup vs FP32:  {fp32_time / bf16_time:.3f}x")




