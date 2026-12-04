import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# Variable	      Meaning
# X	              Input image tensor
# W	              Convolution filter / weights
# Y	              Output tensor jisme result store hoga

# Input image ki dimensions
# N: tl.constexpr
# C_IN: tl.constexpr
# H: tl.constexpr
# WIDTH: tl.constexpr

# Filter / kernel dimensions
# C_OUT: tl.constexpr  Total filters / output channels
# KH: tl.constexpr     Filter height
# KW: tl.constexpr     Filter width

# Output dimensions   Ye convolution ke baad output image ki height aur width hain.
# H_OUT: tl.constexpr
# W_OUT: tl.constexpr

# Convolution configuration
# STRIDE: tl.constexpr
# PADDING: tl.constexpr

# BLOCK_SIZE: tl.constexpr
# Ye Triton-specific variable hai.
# Ek Triton program ek baar mein kitne output elements process karega.

# Jab kisi variable ko tl.constexpr declare karte hain, Triton uski value ko compile time par use kar sakta hai. Isse loops aur indexing jaise operations optimize ho sakte hain.


@triton.jit
def conv2d_kernel(X, W, Y, N: tl.constexpr, C_IN: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
                  C_OUT: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr, H_OUT: tl.constexpr,
                  W_OUT: tl.constexpr, STRIDE: tl.constexpr, PADDING: tl.constexpr, BLOCK_SIZE: tl.constexpr,):

    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    first_lane = tl.arange(0, BLOCK_SIZE) == 0

    total = N * C_OUT * H_OUT * W_OUT

    mask = offsets < total

    # Decode output positions
    ow = offsets % W_OUT                       #ow = Output width position
    oh = (offsets // W_OUT) % H_OUT            #oh = Output height position
    oc = (offsets // (W_OUT * H_OUT)) % C_OUT  #oc = Output channel
    n = offsets // (W_OUT * H_OUT * C_OUT)     #n  = Image/batch number

    #means from this GPU understands on which image , which channel, and which pixel he is working 

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)  #accumulator
    # print("acc", acc)

    # Standard convolution
    for ci in range(C_IN):       #ci: input channel select
        for kh in range(KH):     #kh: filter height position.
            for kw in range(KW): #kw: filter width position.

                # Input image mein current filter position ke corresponding pixel ka coordinate calculate karta hai.
                ih = oh * STRIDE - PADDING + kh
                iw = ow * STRIDE - PADDING + kw

                input_idx = (n * C_IN * H * WIDTH + ci * H * WIDTH + ih * WIDTH + iw)

                weight_idx = (oc * C_IN * KH * KW + ci * KH * KW + kh * KW + kw)

                valid = (mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < WIDTH))

                x = tl.load(X + input_idx, mask=valid, other=0.0)
                w = tl.load(W + weight_idx, mask=mask, other=0.0)

                # main convolution operation
                acc += x * w

    tl.store(Y + offsets, acc, mask=mask)

def triton_conv2d(x, weight, stride=1, padding=0, block_size=128):

    assert x.is_cuda and weight.is_cuda
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.dtype == torch.float32
    assert weight.dtype == torch.float32

    N, C_IN, H, WIDTH = x.shape

    C_OUT, _, KH, KW = weight.shape

    H_OUT = (H + 2 * padding - KH) // stride + 1
    W_OUT = (WIDTH + 2 * padding - KW) // stride + 1

    output = torch.empty((N, C_OUT, H_OUT, W_OUT),device=x.device, dtype=x.dtype)

    total = output.numel()
    grid = (triton.cdiv(total, block_size),)

    conv2d_kernel[grid](x, weight, output, N, C_IN, H, WIDTH, C_OUT, KH, KW, H_OUT, W_OUT, stride, padding, 
                         block_size, num_warps=4)

    return output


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


if __name__ == "__main__":

    torch.manual_seed(42)

    device = "cuda"

    # Input: N, C_IN, H, W
    # 4 images, each having 3 channels (RGB), with resolution 32×32.
    x = torch.randn(4, 3, 32, 32, device=device, dtype=torch.float32).contiguous()

    # Weight: C_OUT, C_IN, KH, KW
    # 16 filters, every filter will process 3 input channels, filter size 3x3
    weight = torch.randn(16, 3, 3, 3, device=device, dtype=torch.float32).contiguous()

    stride = 1
    padding = 1

    # PyTorch reference
    pytorch_output = F.conv2d(x, weight, stride=stride, padding=padding)

    # Triton output
    triton_output = triton_conv2d(x, weight, stride=stride, padding=padding)

    # Correctness
    max_error = (pytorch_output - triton_output ).abs().max().item()

    mean_error = (pytorch_output - triton_output).abs().mean().item()

    print("\n========== CORRECTNESS ==========")
    print("PyTorch shape:", pytorch_output.shape)
    print("Triton shape:", triton_output.shape)
    print("Max error:", max_error)
    print("Mean error:", mean_error)

    print("Allclose:", torch.allclose(pytorch_output, triton_output, rtol=1e-4, atol=1e-4 ))

    # Benchmark
    pytorch_fn = lambda: F.conv2d(x, weight, stride=stride, padding=padding)

    triton_fn = lambda: triton_conv2d(x, weight, stride=stride, padding=padding)

    pytorch_ms = benchmark(pytorch_fn)
    triton_ms = benchmark(triton_fn)

    print("\n========== PERFORMANCE ==========")
    print(f"PyTorch Conv2D: {pytorch_ms:.4f} ms")
    print(f"Triton Conv2D:  {triton_ms:.4f} ms")
    print(f"Speedup:        {pytorch_ms / triton_ms:.3f}x")