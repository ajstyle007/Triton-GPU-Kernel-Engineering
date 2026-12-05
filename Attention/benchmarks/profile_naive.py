import torch
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import importlib.util

kernel_path = os.path.join(BASE_DIR, "triton", "naive_attention.py")

spec = importlib.util.spec_from_file_location("naive_attention", kernel_path)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

triton_attention = module.triton_attention

B, H, N, D = 1, 1, 128, 64

q = torch.randn(B, H, N, D, device="cuda")
k = torch.randn_like(q)
v = torch.randn_like(q)

# Warm-up: Triton compilation and initial execution
for _ in range(5):
    triton_attention(q, k, v)

torch.cuda.synchronize()

# One execution for profiling
triton_attention(q, k, v)
torch.cuda.synchronize()


# Metric	              Result	Meaning
# Grid size	          128	    128 Triton programs
# SM count	          16	    GPU 16 compute units
# Waves per SM	      0.89	    Full device utilization workload small
# Achieved occupancy	  61.41%	Active warps measured level
# Theoretical occupancy	75%	    Register limit ke under maximum
# Registers/thread	  56	    Register usage relatively high
# Kernel duration	      11.87 µs	Profiled execution duration
# DRAM throughput	      10.19%	DRAM bandwidth ka low utilization


# Nsight Compute findings
# L1/TEX hit rate
# 86.97%

# L2 hit rate
# 88.91%

# Scheduler: no eligible warp
# 51.38%

# L1TEX dependency stalls
# 30.8%

# FP32 non-fused instructions
# 169,984