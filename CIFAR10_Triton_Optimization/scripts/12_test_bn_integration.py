import os, sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import triton.testing

from models.model import create_model
from triton_kernels.batch_norm import triton_batch_norm

# Load trained model
device = "cuda"

model = create_model(num_classes=10).to(device)

checkpoint = torch.load("models/mobilenet_cifar10.pth", map_location=device, weights_only=True)

model.load_state_dict(checkpoint)
model.eval()

# Select the first real BatchNorm layer
bn = model.features[0][1]
bn.eval()


with torch.no_grad():
    mean = bn.running_mean.detach()
    invstd = torch.rsqrt(bn.running_var.detach() + bn.eps)
    weight = bn.weight.detach()
    bias = bn.bias.detach()


# Actual activation shape from MobileNetV3, batch size 16
x = torch.randn(16, 16, 48, 48, device=device)

# PyTorch reference
with torch.inference_mode():
    y_torch = bn(x)
    y_triton = triton_batch_norm(x, bn, mean, invstd, weight, bias)

torch.cuda.synchronize()


# Correctness
max_error = (y_torch - y_triton).abs().max().item()
mean_error = (y_torch - y_triton).abs().mean().item()

print("\n--- Correctness ---")
print("Max error:", max_error)
print("Mean error:", mean_error)
print("Allclose:", torch.allclose(y_torch, y_triton, atol=1e-4, rtol=1e-4))

# Benchmark
for _ in range(20):
    bn(x)
    triton_batch_norm(x, bn, mean, invstd, weight, bias)

torch.cuda.synchronize()

torch_ms = triton.testing.do_bench(lambda: bn(x))
triton_ms = triton.testing.do_bench(lambda: triton_batch_norm(x, bn, mean, invstd, weight, bias))

print("\n--- Latency ---")
print(f"PyTorch BN: {torch_ms:.4f} ms")
print(f"Triton BN:  {triton_ms:.4f} ms")
print(f"Speedup:    {torch_ms / triton_ms:.3f}x")



shapes = [
    (16, 16, 48, 48),
    (16, 72, 12, 12),
    (16, 96, 6, 6),
    (16, 240, 6, 6),
    (16, 576, 3, 3),
]

print("\n--- Multi-shape BN benchmark ---")

for shape in shapes:
    x = torch.randn(*shape, device=device)

    # Use matching BN channel count
    channels = shape[1]
    bn_layer = torch.nn.BatchNorm2d(channels).to(device).eval()

    with torch.no_grad():
        mean = bn.running_mean.detach()
        invstd = torch.rsqrt(bn.running_var.detach() + bn.eps)
        weight = bn.weight.detach()
        bias = bn.bias.detach()

    for _ in range(30):
        bn_layer(x)
        triton_batch_norm(x, bn_layer, mean, invstd, weight, bias)

    torch.cuda.synchronize()

    torch_ms = triton.testing.do_bench(lambda: bn_layer(x))
    triton_ms = triton.testing.do_bench(
        lambda: triton_batch_norm(x, bn_layer, mean, invstd, weight, bias)
    )

    print(
        f"{str(shape):24} "
        f"PyTorch={torch_ms:.4f} ms | "
        f"Triton={triton_ms:.4f} ms | "
        f"Speedup={torch_ms / triton_ms:.3f}x"
    )



# --- Correctness ---
# Max error: 1.52587890625e-05
# Mean error: 9.938244716067857e-08
# Allclose: True

# --- Latency ---
# PyTorch BN: 0.0516 ms
# Triton BN:  0.0485 ms
# Speedup:    1.065x

# --- Multi-shape BN benchmark ---
# (16, 16, 48, 48)         PyTorch=0.0514 ms | Triton=0.0483 ms | Speedup=1.064x
# (16, 72, 12, 12)         PyTorch=0.0185 ms | Triton=0.0161 ms | Speedup=1.146x
# (16, 96, 6, 6)           PyTorch=0.0099 ms | Triton=0.0085 ms | Speedup=1.163x
# (16, 240, 6, 6)          PyTorch=0.0165 ms | Triton=0.0138 ms | Speedup=1.198x
# (16, 576, 3, 3)          PyTorch=0.0318 ms | Triton=0.0101 ms | Speedup=3.164x
