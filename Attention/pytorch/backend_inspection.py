import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

DEVICE = "cuda"

B, H, N, D = 1, 1, 128, 64

q = torch.randn(B, H, N, D, device=DEVICE)
k = torch.randn_like(q)
v = torch.randn_like(q)

# Profile SDPA execution
with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ]
) as prof:

    with torch.inference_mode():
        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True
        )

    torch.cuda.synchronize()

print("\n========== SDPA OPERATORS ==========")

for event in prof.key_averages():
    if "scaled_dot_product" in event.key:
        print(event.key)

print("\n========== CUDA KERNELS ==========")

for event in prof.events():
    if event.device_type == torch.profiler.DeviceType.CUDA:
        print(event.name)

print("\nBackend inspection completed!")
