import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch

from triton_kernels.depthwise_horizontal_v2 import triton_depthwise_horizontal_v2

x = torch.randn(16, 16, 64, 64, device="cuda")
weight = torch.randn(16, 1, 3, 3, device="cuda")

triton_depthwise_horizontal_v2(
    x, weight, BLOCK_SIZE=128,
    OUTS_PER_THREAD=4, num_warps=4
)

kernel = next(
    k for k in triton_depthwise_horizontal_v2.__globals__.values()
    if getattr(k, "__name__", "") == "depthwise_horizontal_v2_kernel"
)

compiled = kernel[(1, 16)](
    x, weight, torch.empty_like(x),
    16, 64, 64, 128, 4,
    num_warps=4
)

print("Registers:", compiled.n_regs)
print("Shared memory:", compiled.metadata.shared)
print("PTX size:", len(compiled.asm["ptx"]))
print("SASS size:", len(compiled.asm["sass"]))
print("Global load instructions in PTX:",
      compiled.asm["ptx"].count("ld.global"))

Path("horizontal_v2.ptx").write_text(compiled.asm["ptx"])
print("Saved horizontal_v2.ptx")
