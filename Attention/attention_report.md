
# Attention Kernel Engineering — Triton

## 1. Project Overview

This project explores the implementation and optimization of attention mechanisms using NVIDIA Triton.

The primary objective was to understand GPU-level attention computation, memory access patterns, tiling, online softmax, and FlashAttention concepts through hands-on kernel development.

**Hardware:** NVIDIA RTX 2050 (4GB VRAM)  
**Compute Capability:** 8.6  
**Framework:** PyTorch + Triton  
**Data Type:** FP32  
**Head Dimension:** 64

---

## 2. Attention Fundamentals

Studied and implemented the core Scaled Dot-Product Attention operation.

Formula:

Attention(Q, K, V) = softmax(QKᵀ / √dₖ)V

Concepts covered:

- Query, Key and Value matrices.
- Scaled dot-product attention.
- Softmax computation.
- Causal masking.
- Sequence length and head dimension.
- Attention computation and memory requirements.

---

## 3. Naive Attention Implementation

Implemented a basic attention kernel in Triton.

The implementation helped understand:

- QKᵀ computation.
- Scaling and softmax.
- Attention probability calculation.
- Probability-weighted Value aggregation.
- GPU kernel execution and memory access.

The naive implementation was used as a learning baseline.

**Note:** The multi-head naive implementation did not pass correctness testing and was excluded from valid performance comparisons.

---

## 4. Tiled Attention Implementation

Implemented a tiled attention kernel using Triton.

Key techniques:

- Query, Key and Value block loading.
- Tiled matrix multiplication.
- Online softmax.
- Running maximum and normalization sum.
- Streaming accumulation of attention outputs.
- Causal masking within tiles.

The implementation avoids materializing the complete attention score matrix in global memory.

### Online Softmax

Maintained running statistics:

- Running maximum (m)
- Running normalization sum (l)
- Output accumulator (acc)

These statistics allow attention to be computed incrementally across Key/Value blocks.

---

## 5. FlashAttention Concepts

Explored the fundamental ideas behind FlashAttention.

Concepts understood:

- Tiling to reduce global memory traffic.
- Online softmax for numerically stable computation.
- Streaming accumulation.
- Avoiding materialization of the full attention matrix.
- Combining multiple attention operations within a tiled kernel.

The implemented kernel is FlashAttention-inspired and demonstrates its core forward-pass concepts. It is not a complete reproduction of the FlashAttention implementation.

---

## 6. Multi-Head Attention

Extended the tiled attention implementation to support:

- Batch dimension (B)
- Number of attention heads (H)
- Sequence length (N)
- Head dimension (D)

Input shape:

(B, H, N, D)

Test workload:

B = 4  
H = 8  
N = 1024  
D = 64

Implemented separate GPU program IDs for:

- Sequence tiles.
- Attention heads.
- Batch elements.

This enabled independent attention computation across batches and heads.

---

## 7. Correctness Results

### Multi-Head Tiled Attention

| Metric | Result |
|---|---:|
| Batch size | 4 |
| Attention heads | 8 |
| Sequence length | 1024 |
| Head dimension | 64 |
| Maximum absolute error | 2.68220901e-06 |
| Correctness | PASS |

Reference: PyTorch Scaled Dot-Product Attention (SDPA).

---

## 8. Benchmark Results

### Single-Head Attention

At N = 512, D = 64:

| Implementation | Average Latency |
|---|---:|
| PyTorch SDPA | 0.0987 ms |
| Tiled Triton | 0.0671 ms |

Observed speedup: approximately 1.47x.

At N = 1024, D = 64:

| Implementation | Average Latency |
|---|---:|
| PyTorch SDPA | ~0.217 ms |
| Tiled Triton | ~0.2357 ms |

The Triton implementation was slower for this workload.

### Multi-Head Attention

Workload: B=4, H=8, N=1024, D=64.

| Implementation | Average Latency |
|---|---:|
| PyTorch SDPA | 3.678764 ms |
| Tiled Triton | 15.604555 ms |

Tiled Triton correctness: PASS.

Observed performance: approximately 4.24x slower than PyTorch SDPA.

Note: Benchmark results depend on hardware, workload, precision, kernel configuration and execution environment.

---

## 9. GPU Profiling and Optimization Experiments

Used NVIDIA Nsight Compute to investigate GPU kernel performance.

Hardware characteristics:
- NVIDIA RTX 2050.
- Compute Capability 8.6.
- 16 Streaming Multiprocessors.

Profiling observations:

- Register usage and shared memory consumption were investigated.
- No register spilling was observed in the profiled configuration.
- Shared-memory access patterns showed excess wavefront activity.
- Memory access behavior and kernel utilization were examined.
- Global-to-shared memory operations were investigated.

Tile configurations were experimentally evaluated, including different BLOCK_M and BLOCK_N values.

The optimal configuration varied with sequence length and workload.

---

## 10. Known Limitations

- Current implementation primarily targets FP32.
- Head dimension is restricted to the configured BLOCK_D.
- The implementation focuses on forward attention.
- Backward attention is not implemented.
- No production-grade FlashAttention-2 scheduling or warp specialization.
- No KV-cache integration.
- Multi-head Triton performance is currently behind PyTorch SDPA for the tested workload.
- Performance tuning is hardware and workload dependent.

---

## 11. Key Learnings

Through this project, the following GPU engineering concepts were explored:

1. Attention computation at GPU kernel level.
2. Triton programming and GPU execution grids.
3. Tiled matrix multiplication.
4. Online softmax.
5. Memory-efficient attention computation.
6. Batch and multi-head indexing.
7. Correctness validation against PyTorch.
8. Benchmarking GPU kernels.
9. Nsight Compute profiling.
10. Understanding performance bottlenecks and hardware limitations.

---

## 12. Conclusion

This project provided practical experience in implementing attention mechanisms using Triton, progressing from naive attention to tiled and multi-head attention.

The primary outcome was understanding how attention computation maps onto GPU hardware, how tiling and online softmax reduce intermediate memory requirements, and how performance depends on workload and hardware characteristics.

The implementation serves as a foundation for future work in LLM inference optimization, custom GPU kernels and GPU performance engineering.
