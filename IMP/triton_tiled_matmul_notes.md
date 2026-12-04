# Triton Tiled Matrix Multiplication --- Notes

**Goal:** Samajhna ki Triton mein tiled matrix multiplication kaise kaam
karti hai, `BM`, `BN`, `BK` kya hain, grid kaise banti hai, aur
`tl.store()` loop ke bahar kyun hota hai.

## 1. Matrix multiplication

Hum `A (M, K)` aur `B (K, N)` multiply karte hain. Output `C = A @ B` ka
shape `(M, N)` hota hai.

Har output element:

\[ C\[i,j\] = `\sum`{=tex}\_{k=0}\^{K-1} A\[i,k\]
`\times `{=tex}B\[k,j\] \]

Yani `A` ki row aur `B` ke column ka dot product.

## 2. Tiling kya hai?

``` python
BM, BN, BK = 32, 32, 32
```

-   `BM=32`: har program output ki 32 rows handle karta hai.
-   `BN=32`: har program output ki 32 columns handle karta hai.
-   Har program output ka `32 × 32` tile calculate karta hai.
-   `BK=32`: K dimension ko har iteration mein 32 values ke chunks mein
    process karte hain.

**Yaad rakho:** `BM`/`BN` output tile ka size hain; `BK` K dimension ka
per-iteration chunk size hai.

## 3. Grid calculation

``` python
grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
```

`triton.cdiv(a, b)` ceiling division karta hai. Agar `M=N=512` aur
`BM=BN=32`:

-   Row tiles: `512/32 = 16`
-   Column tiles: `512/32 = 16`
-   Grid: `(16, 16)`
-   Total programs: `16 × 16 = 256`

Har program output ke ek alag `32 × 32` tile ko calculate karta hai.

## 4. Kernel ke parts

### A. Program ka tile select karna

``` python
pid_m = tl.program_id(0)
pid_n = tl.program_id(1)
```

Har program ko grid mein ID milti hai. `pid_m` row tile select karta hai
aur `pid_n` column tile. Misal ke liye `pid_m=1`, `BM=32` ho to output
rows `32–63` handle hongi.

### B. Indices banana

``` python
rows = pid_m * BM + tl.arange(0, BM)
cols = pid_n * BN + tl.arange(0, BN)
ks = tl.arange(0, BK)
```

`tl.arange(0, 32)` indices `0` se `31` tak banata hai. `rows` aur `cols`
current output tile ki positions hain; `ks` current K chunk ki positions
hain.

### C. Accumulator banana

``` python
acc = tl.zeros((BM, BN), dtype=tl.float32)
```

Ye `32 × 32` zero matrix hai. Har K chunk ka result ismein add hota
rahega.

### D. K dimension ko chunks mein process karna

``` python
for start_k in range(triton.cdiv(K, BK)):
    k = start_k * BK + ks
```

`K=512`, `BK=32`, isliye loop `512/32 = 16` baar chalega. Har iteration
K dimension ka agla 32-element chunk process karti hai.

### E. A aur B ke tiles load karna

``` python
a = tl.load(
    A + rows[:, None] * K + k[None, :],
    mask=(rows[:, None] < M) & (k[None, :] < K),
    other=0,
)

b = tl.load(
    B + k[:, None] * N + cols[None, :],
    mask=(k[:, None] < K) & (cols[None, :] < N),
    other=0,
)
```

Har iteration mein `a` aur `b` ke `32 × 32` tiles load hote hain.
`tl.load` memory se data laata hai. `mask` boundary ke bahar ke indices
ko protect karta hai; masked positions ke liye `other=0` use hota hai.
`[:, None]` / `[None, :]` dimensions expand karke 2D index grids banate
hain.

### F. Multiply aur accumulate

``` python
acc += tl.dot(a, b)
```

`32 × 32` tile ko doosre `32 × 32` tile se multiply karte hain. Result
`acc` mein add hota hai. 16 iterations ke baad `acc` mein poora output
tile ready hota hai.

### G. Final tile store karna

``` python
c_offsets = rows[:, None] * N + cols[None, :]
mask_c = (rows[:, None] < M) & (cols[None, :] < N)
tl.store(C + c_offsets, acc, mask=mask_c)
```

**`tl.store()` loop ke bahar hai.** Is tarah saare K chunks accumulate
hone ke baad final tile output matrix mein write hota hai. Agar store
loop ke andar ho, to har iteration mein partial result baar-baar write
hota aur unnecessary writes hote.

## 5. Complete runnable code

File name: `10.tiled_matmul.py`

``` python
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(
    A, B, C,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for start_k in range(triton.cdiv(K, BK)):
        k = start_k * BK + ks

        a = tl.load(
            A + rows[:, None] * K + k[None, :],
            mask=(rows[:, None] < M) & (k[None, :] < K),
            other=0,
        )
        b = tl.load(
            B + k[:, None] * N + cols[None, :],
            mask=(k[:, None] < K) & (cols[None, :] < N),
            other=0,
        )

        acc += tl.dot(a, b)

    c_offsets = rows[:, None] * N + cols[None, :]
    mask_c = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(C + c_offsets, acc, mask=mask_c)


def main():
    M, K, N = 512, 512, 512
    A = torch.randn((M, K), device="cuda", dtype=torch.float32)
    B = torch.randn((K, N), device="cuda", dtype=torch.float32)
    C = torch.empty((M, N), device="cuda", dtype=torch.float32)

    BM, BN, BK = 32, 32, 32
    print("Block sizes -> BM:", BM, "BN:", BN, "BK:", BK)

    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    compiled = matmul_kernel[grid](
        A, B, C, M, N, K, BM, BN, BK, num_warps=4
    )
    torch.cuda.synchronize()

    expected = A @ B
    print("GPU:", torch.cuda.get_device_name())
    print("Grid:", grid)
    print("Total programs:", grid[0] * grid[1])
    print("Output shape:", tuple(C.shape))
    print("Correct:", torch.allclose(C, expected, atol=1e-1, rtol=1e-1))
    print("Registers/thread:", compiled.n_regs)
    print("Shared memory:", compiled.metadata.shared, "bytes")


if __name__ == "__main__":
    main()
```

Run in PowerShell:

``` powershell
cd "D:\deep learning\research_paper\GPU"
python "10.tiled_matmul.py"
```

## 6. Output ka meaning

RTX 2050 par is setup ka pehle observed output:

``` text
Block Sizes -> BM: 32 BN: 32 BK: 32
GPU: NVIDIA GeForce RTX 2050
Output shape: (512, 512)
Correct: True
Registers/thread: 52
Shared memory: 20480 bytes
```

-   `Correct: True`: Triton output PyTorch `A @ B` ke close hai, given
    tolerance ke andar.
-   `Registers/thread: 52`: compiler ke compiled kernel ka reported
    register usage.
-   `Shared memory: 20480 bytes`: compiled kernel ke liye reported
    shared-memory allocation.
-   Ye resource numbers useful diagnostics hain, lekin akele performance
    ka verdict nahi dete.

## 7. Registers vs shared memory

-   **Registers:** har thread ki fast, limited storage; temporary values
    ke liye.
-   **Shared memory:** thread block ke threads ke beech shared on-chip
    storage; tiled computation mein data reuse ke liye useful.
-   Triton compiler kaafi resource management khud karta hai. Is code
    mein humne manually shared memory allocate nahi ki.
-   Exact compiler behavior GPU aur Triton version par depend kar sakta
    hai.

## 8. Quick revision

  Term               Meaning
  ------------------ -----------------------------------
  `BM`               Output tile ki rows
  `BN`               Output tile ke columns
  `BK`               Har loop iteration ka K chunk
  `pid_m`, `pid_n`   Current output tile ki grid IDs
  `tl.arange()`      Index range
  `acc`              Partial results ka accumulator
  `tl.load()`        Input tile load karta hai
  `tl.dot(a, b)`     Tile matrix multiplication
  `tl.store()`       Final output tile write karta hai
  `num_warps=4`      Program ke liye configured warps
  `grid`             Programs ka arrangement/count

## 9. Self-check

1.  `BM=32`, `BN=32`: ek program kitne output elements calculate karta
    hai?\
    **Answer:** `32 × 32 = 1024`.

2.  `K=512`, `BK=32`: K loop kitni baar chalega?\
    **Answer:** `512/32 = 16`.

3.  `tl.store()` loop ke baad kyun hai?\
    **Answer:** Saare K chunks accumulate hone ke baad final tile ek
    baar write karne ke liye.

4.  `M=N=512`, `BM=BN=32`: total programs kitne?\
    **Answer:** `16 × 16 = 256`.

## Main takeaway

Tiled matmul mein **har Triton program output matrix ka ek chhota tile
calculate karta hai**. Woh K dimension ko chunks mein process karta hai,
har chunk ka result accumulator mein add karta hai, aur loop complete
hone par final tile output matrix mein store karta hai.
