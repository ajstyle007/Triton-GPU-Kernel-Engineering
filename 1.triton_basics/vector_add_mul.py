import torch
import triton
import triton.language as tl


A = [10, 20, 30, 40]
B = [1,  2,  3,  4]

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    output_add = x + y

    tl.store(output_ptr + offsets, output_add, mask=mask)

@triton.jit
def mul_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    output_mul = x * y

    tl.store(output_ptr + offsets, output_mul, mask=mask) 


def add(x: torch.Tensor, y: torch.Tensor):

    output = torch.empty_like(x)
    n_elements = x.numel()

    BLOCK_SIZE = 4

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    add_kernel[grid](x,y, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return output

def multiply(x: torch.Tensor, y: torch.Tensor):

    output = torch.empty_like(x)
    n_elements = x.numel()

    BLOCK_SIZE = 4

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    mul_kernel[grid](x,y, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return output


if __name__ == "__main__":

    assert torch.cuda.is_available()

    x = torch.tensor(A, device="cuda", dtype=torch.float32)
    y = torch.tensor(B, device="cuda", dtype=torch.float32)

    output_triton_add = add(x, y)
    output_triton_mul = multiply(x, y)

    output_pytorch_add = x + y
    output_pytorch_mul = x * y
     
    print("Input :", x, y)
    print("Output add:", output_triton_add)
    print("Output Multiply:", output_triton_mul)
    print("="*50)
    print("Output_pytorch_add:", output_pytorch_add)
    print("Output_pytorch_mul:", output_pytorch_mul)

    # Check if results match
    max_diff_add = torch.max(torch.abs(output_triton_add - output_pytorch_add))
    max_diff_mul = torch.max(torch.abs(output_triton_mul - output_pytorch_mul))

    print(f"Max difference between Triton and PyTorch(add): {max_diff_add.item()}")
    print(f"Max difference between Triton and PyTorch(Mul): {max_diff_mul.item()}")
        
    if max_diff_add < 1e-5 and max_diff_mul < 1e-5:
        print("Success! Your Triton kernel ran correctly.")
    else:
        print("Results differ. Please check the implementation.")


# Output

# Input : tensor([10., 20., 30., 40.], device='cuda:0') tensor([1., 2., 3., 4.], device='cuda:0')
# Output add: tensor([11., 22., 33., 44.], device='cuda:0')
# Output Multiply: tensor([ 10.,  40.,  90., 160.], device='cuda:0')
# ==================================================
# Output_pytorch_add: tensor([11., 22., 33., 44.], device='cuda:0')
# Output_pytorch_mul: tensor([ 10.,  40.,  90., 160.], device='cuda:0')
# Max difference between Triton and PyTorch(add): 0.0
# Max difference between Triton and PyTorch(Mul): 0.0
# Success! Your Triton kernel ran correctly.