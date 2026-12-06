## Phase 1 — Algorithmic optimization
### Current phase
1. Naive Attention (completed)
- One program per query token.
- Full K/V loading.
- Softmax and weighted sum.
- Correctness and baseline benchmark.
2. Tiled Attention (next)
- BLOCK_M = 16: query tile.
- BLOCK_N = 32: key/value tile.
- Reuse K/V tiles across multiple queries.
- Reduce redundant memory operations.
3. Online Softmax
- Running maximum.
- Running exponential sum.
- Running weighted output.
- Avoid storing the complete attention matrix.
4. FlashAttention-style kernel
- Combine tiling + online softmax.
- Keep intermediate results in GPU on-chip memory.
- Avoid materializing the full N × N attention matrix.
  
## Phase 2 — Memory optimization
5. Memory coalescing
- Optimize adjacent threads' memory access.
- Study tensor layouts and strides.
- Reduce unnecessary memory transactions.
6. Data reuse
- Reuse Q/K/V tiles.
- Reduce repeated global-memory loads.
- Explore shared memory and registers.
7. Memory hierarchy
- Understand registers, shared memory, L1 and L2 cache.
- Analyze memory bandwidth and cache hit rates.
  
## Phase 3 — Compute optimization
8. Warp and block tuning
- Experiment with num_warps.
- Tune BLOCK_M, BLOCK_N, BLOCK_D.
- Explore num_stages.
- Study occupancy and register pressure.
9. Tensor Core optimization
- FP16 and BF16.
- Tensor Core matrix multiplication.
- Compare against FP32.
- Study precision versus numerical error.
10. Kernel fusion
- Fuse QKᵀ, scaling, masking and softmax.
- Fuse probability × V.
- Reduce kernel launches and intermediate tensors.
  
## Phase 4 — Advanced optimization
11. FlashAttention-2 concepts
- Better work partitioning.
- Reduce synchronization.
- Improve parallelism across thread blocks.
12. Persistent kernels
- Persistent CTA scheduling.
- Better control over workload distribution.
13. Advanced attention variants
- Causal attention.
- Multi-Query Attention (MQA).
- Grouped-Query Attention (GQA).
- Variable-length attention.
- Sliding-window attention.
- Paged attention concepts.
  
## Phase 5 — Performance engineering
14. Profiling and benchmarking
- Nsight Compute.
- Nsight Systems.
- Roofline analysis.
- Occupancy, bandwidth and instruction analysis.
- Latency versus throughput.
- Benchmark across sequence lengths.