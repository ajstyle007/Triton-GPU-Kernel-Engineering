import torch
import triton
import triton.language as tl

A = [10, 20, 30, 40, 50, 60, 70, 80]
BLOCK_SIZE = 4
# We Want:
# Program 0 → A[0], A[1], A[2], A[3]
# Program 1 → A[4], A[5], A[6], A[7]

@triton.jit
def kernel_understand(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    # offsets = tl.arange(0, 4)  => [0, 1, 2, 3] means in 4 positions in current program 

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    ## Now program 0:
    # pid = 0
    # BLOCK_SIZE = 4

    # offsets = 0 × 4 + [0,1,2,3] = [0,1,2,3]
    # Program 0 → A[0:4]

    ## Now program 1: 
    # pid = 1
    # BLOCK_SIZE = 4

    # offsets = 1 × 4 + [0,1,2,3] = [4,5,6,7]
    # So: Program 1 → A[4:8]

    # So tl.arange() basically gives us positions within the current tile/program.


    # Next lets say we have pid = 1 , BLOCK_SIZE = 4
    # So offsets = [4, 5, 6, 7] means we need A[4], A[5], A[6], A[7]

    x = tl.load(x_ptr + offsets)

    # x_ptr => In GPU memory this represents A array's starting address like A[4] here
    # x_ptr + [4,5,6,7]
    # conceptually means: A + 4, A + 5, A + 6, A + 7   So we access: A[4] A[5] A[6] A[7]
    # x = tl.load(x_ptr + offsets) loads those values.  Result conceptually: x = [50, 60, 70, 80]

    # till now we have load the data now we will add +1 in every datapoint.
    # Conceptually:   [10, 20, 30, 40]
    #                      ↓ +1
    #                 [11, 21, 31, 41]

    output = x + 1  

    # till now it is still in GPU's Triton temporary computation, 
    #  this is not automcally saving in GPU memory for that we have do

    tl.store(output_ptr + offsets, output) 

    # what is output_ptr => x_ptr -> Input array, output_ptr -> Output array
    # Suppose: Input: A = [10,20,30,40,50,60,70,80]
            #    Output: B = [ ?, ?, ?, ?, ?, ?, ?, ? ]
    
    # Program 0: offsets = [0,1,2,3] output = [11,21,31,41]
    # then tl.store(output_ptr + offsets, output)
    # means: B[0] = 11 B[1] = 21 B[2] = 31 B[3] = 41
    # Program 1 similarly:  offsets = [4,5,6,7]  output = [51,61,71,81]
    # and stores: B[4] = 51 B[5] = 61 B[6] = 71 B[7] = 81

    # Final: B = [11,21,31,41,51,61,71,81]

    # GPU Memory => LOAD => Computation => STORE => GPU Memory
    # in triton same thing
    # x = tl.load(...)
    # output = x + 1
    # tl.store(...)

    # So:
    # tl.load() → memory se read
    # + 1 → computation
    # tl.store() → memory mein write


    # next mask
    # Problem  N = 10 BLOCK_SIZE = 4
    # Programs:
    # Program 0 → [0,1,2,3]   ✅
    # Program 1 → [4,5,6,7]   ✅
    # Program 2 → [8,9,10,11]  ❌

    # Array:
    # Index:  0   1  2  3   4  5  6   7  8  9
    #     ───────────────────────────────────
    # Valid:  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓

    # we have to check which index is actually inside the array 
    # lets make mask 
    
    # n_elements = number of elements in A
    mask = offsets < n_elements

    # Program 2: offsets: [8, 9, 10, 11] offsets < 10: [True, True, False, False]   Perfect.
    # means 8  → valid 9  → valid 10 → invalid 11 → invalid

    x = tl.load(x_ptr + offsets, mask=mask)
    # means where the mask in True only from where load the value from the mermory
    # A[8] → LOAD ✅ A[9] → LOAD ✅   A[10] → DON'T LOAD ❌  A[11] → DON'T LOAD ❌

    tl.store(output_ptr + offsets, output, mask=mask)

# now we will launch this program on GPU
# we have little bit different syntax in triton
# kernel[grid](...)
# what is grid: Grid tells us how much triton programs instances luanch
# example N = 10 BLOCK_SIZE = 4 every program will handle 4 elements 10 / 4 = 2.5 so 3 programs
# Conceptually:
# Program 0 → 0,1,2,3
# Program 1 → 4,5,6,7
# Program 2 → 8,9,(10),(11)
#                   ↑    ↑
#                   invalid   last elements will handled by mask
def add_one(x: torch.Tensor, y: torch.Tensor):
    n_elements = x.numel()
    output = torch.empty_like(x)

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    # cdiv = ceiling division
    # cdiv(10, 4) = 3
    # Normal division: 10 / 4 = 2.5  Ceiling: ceil(2.5) = 3

    kernel_understand[grid](x, output, n_elements, BLOCK_SIZE=4)

    # if grid = (3,)
    # then conceptually:
    # GPU
    #     │
    #     ├── Program 0
    #     ├── Program 1
    #     └── Program 2

    # and in every program 
    # pid = tl.program_id(0)
    # Program 0 → pid = 0
    # Program 1 → pid = 1
    # Program 2 → pid = 2


# CUDA vs Triton connection

# CUDA       Triton
# Grid       Grid 
#  ↓           ↓    
# Blocks     Programs
#  ↓           ↓ 
# Threads    Tiles / vectors

# For our example:
# CUDA-ish thinking:

# Block 0 → threads process 0–3
# Block 1 → threads process 4–7
# Block 2 → threads process 8–9


# Triton:

# Program 0 → tile [0,1,2,3]
# Program 1 → tile [4,5,6,7]
# Program 2 → tile [8,9,10,11]
#                          ↑
#                        masked

# Triton compiler internally decide karta hai ki ye programs GPU ke threads/warps par kaise execute honge.
# Tumhe manually threadIdx, blockIdx manage karne ki zarurat nahi padti.

@triton.jit
def Kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):

    # 1. Current program
    pid = tl.program_id(0)

    # 2. Current program ke elements
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # 3. Valid elements
    mask = offsets < n_elements

    # 4. Memory se read
    x = tl.load(x_ptr + offsets, mask=mask)

    # 5. Computation
    output = x + 1

    # 6. Memory mein write
    tl.store(output_ptr + offsets, output, mask=mask)

def add_one(x):

    # Output ke liye GPU memory allocate
    output = torch.empty_like(x)

    # Total elements
    n_elements = x.numel()

    # Ek program kitne elements handle karega
    BLOCK_SIZE = 4

    # Kitne programs launch karne hain
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    # Triton kernel launch
    Kernel[grid](x, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    return output

if __name__ == "__main__":

    # GPU available hai?
    assert torch.cuda.is_available()

    # GPU par input tensor
    x = torch.tensor(A, device="cuda", dtype=torch.float32)

    # Triton kernel run
    output_triton = add_one(x)

    # Run PyTorch's native addition for comparison
    output_pytorch = x + 1

    print("Input :", x)
    print("Output:", output_triton)
    print("Output_pytorch:", output_pytorch)

    # Check if results match
    max_diff = torch.max(torch.abs(output_triton - output_pytorch))

    print(f"Max difference between Triton and PyTorch: {max_diff.item()}")
        
    if max_diff < 1e-5:
        print("Success! Your Triton kernel ran correctly.")
    else:
        print("Results differ. Please check the implementation.")

#output of above
# Input : tensor([10., 20., 30., 40., 50., 60., 70., 80.], device='cuda:0')
# Output: tensor([11., 21., 31., 41., 51., 61., 71., 81.], device='cuda:0')
# Output_pytorch: tensor([11., 21., 31., 41., 51., 61., 71., 81.], device='cuda:0')
# Max difference between Triton and PyTorch: 0.0
# Success! Your Triton kernel ran correctly.






