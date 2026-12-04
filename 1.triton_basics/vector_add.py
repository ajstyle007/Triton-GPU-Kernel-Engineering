import torch
import triton
import triton.language as tl

# 1. Your Triton Kernel
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)

# 2. Python Wrapper Function to Launch the Kernel
def add(x: torch.Tensor, y: torch.Tensor):
    # Allocate output tensor on the GPU
    output = torch.empty_like(x)
    n_elements = x.numel()

    # Define block size (must be a power of 2)
    BLOCK_SIZE = 1024

    # Calculate grid size (number of program instances to launch)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

    # Launch the kernel
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return output

# 3. Test and Verify
if __name__ == "__main__":
    # Ensure CUDA is available
    assert torch.cuda.is_available(), "CUDA is required to run Triton kernels."

    # Create sample input tensors on the GPU
    size = 98432  # Arbitrary size to test masking
    x = torch.rand(size, device='cuda', dtype=torch.float32)
    y = torch.rand(size, device='cuda', dtype=torch.float32)
    
    # Run your Triton kernel
    output_triton = add(x, y)
    
    # Run PyTorch's native addition for comparison
    output_pytorch = x + y

    # Check if results match
    max_diff = torch.max(torch.abs(output_triton - output_pytorch))
    print(f"Max difference between Triton and PyTorch: {max_diff.item()}")
    
    if max_diff < 1e-5:
        print("Success! Your Triton kernel ran correctly.")
    else:
        print("Results differ. Please check the implementation.")

        