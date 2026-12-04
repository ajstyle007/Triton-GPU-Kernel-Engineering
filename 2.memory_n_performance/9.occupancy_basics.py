
import torch

assert torch.cuda.is_available()

device = torch.cuda.current_device()
props = torch.cuda.get_device_properties(device)

print("GPU:", props.name)
print("Compute capability:", f"{props.major}.{props.minor}")
print("Multiprocessors (SMs):", props.multi_processor_count)
print("Warp size:", props.warp_size)
print("Registers per SM:", props.regs_per_multiprocessor)
print("Max threads per SM:", props.max_threads_per_multi_processor)
print("Max threads per block:", props.max_threads_per_block)


# GPU: NVIDIA GeForce RTX 2050
# Compute capability: 8.6
# Multiprocessors (SMs): 16
# Warp size: 32
# Registers per SM: 65536
# Max threads per SM: 1536
# Max threads per block: 1024
