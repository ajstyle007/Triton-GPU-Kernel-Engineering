import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import triton

from triton_kernels.depthwise_conv2d import depthwise_conv2d_kernel
from triton_kernels.depthwise_conv2d_tiled import depthwise_conv2d_tiled_kernel

# Same workload for both kernels
N, C, H, W = 16, 16, 64, 64
BLOCK_SIZE = 128

x = torch.randn((N, C, H, W), device="cuda", dtype=torch.float32)
weight = torch.randn((C, 1, 3, 3), device="cuda", dtype=torch.float32)
output = torch.empty_like(x)

N, C, H, WIDTH = x.shape
H_OUT = H
W_OUT = WIDTH

C_WEIGHT, ONE, K_H, K_W = weight.shape

# Compile direct kernel
direct_grid = (triton.cdiv(H * W, BLOCK_SIZE), N * C)

direct_kernel = depthwise_conv2d_kernel[direct_grid](x, weight, output,N=N, C=C, H=H, WIDTH=WIDTH,K=K_H, H_OUT=H, W_OUT=W, 
                                                     STRIDE=1, PADDING=1, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)

# Compile tiled kernel
tiled_grid = (triton.cdiv(W, BLOCK_SIZE), N * C * H)

tiled_kernel = depthwise_conv2d_tiled_kernel[tiled_grid](x, weight, output, C=C, H=H, WIDTH=WIDTH, H_OUT=H, W_OUT=W, 
                                                        PADDING=1, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)

# Save PTX
Path("direct_depthwise.ptx").write_text(direct_kernel.asm["ptx"])
Path("tiled_depthwise.ptx").write_text(tiled_kernel.asm["ptx"])

print("PTX files generated successfully!")

# Print compiler resource information
for name, kernel in [
    ("DIRECT", direct_kernel),
    ("TILED", tiled_kernel),
]:
    print(f"\n===== {name} KERNEL =====")
    print("Registers:", kernel.n_regs)
    print("Shared memory:", kernel.metadata.shared)
    print("PTX size:", len(kernel.asm["ptx"]))
    print("Threads per CTA:", kernel.metadata.num_warps * 32)




# PTX files generated successfully!

# ===== DIRECT KERNEL =====
# Registers: 30
# Shared memory: 0
# PTX size: 14559
# Threads per CTA: 128

# ===== TILED KERNEL =====
# Registers: 32
# Shared memory: 1024
# PTX size: 16625
# Threads per CTA: 128