import sys
import torch
import torch.nn.functional as F

M = int(sys.argv[1])

device = "cuda"
K = 4096
N = 4096

W = torch.randn(N, K, device=device)
X = torch.randn(M, K, device=device)

# Warmup outside profiling
for _ in range(10):
    F.linear(X, W)

torch.cuda.synchronize()

# Profile only the target operation
torch.cuda.profiler.start()

Y = F.linear(X, W)

torch.cuda.synchronize()
torch.cuda.profiler.stop()

print(f"Profiled M={M}, output shape={Y.shape}")
