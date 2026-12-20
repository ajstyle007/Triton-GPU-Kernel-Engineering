import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import time
import statistics
import torch

from models.tiny_transformer import TinyTransformer

DEVICE = "cuda"
PROMPT_LENGTH = 8
MAX_NEW_TOKENS = 32
WARMUP_RUNS = 3
BENCHMARK_RUNS = 10

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

model = TinyTransformer().to(DEVICE)
model.eval()

prompt = torch.randint(
    0, 1000, (1, PROMPT_LENGTH), device=DEVICE
)


def benchmark(fn):
    # Warmup
    for _ in range(WARMUP_RUNS):
        fn()

    torch.cuda.synchronize()

    times = []

    for _ in range(BENCHMARK_RUNS):
        torch.cuda.synchronize()
        start = time.perf_counter()

        output = fn()

        torch.cuda.synchronize()
        end = time.perf_counter()

        times.append((end - start) * 1000)

    return statistics.mean(times), output


# Baseline: no KV Cache
print("Benchmarking naive generation...")

naive_time, naive_output = benchmark(
    lambda: model.generate(
        prompt.clone(),
        max_new_tokens=MAX_NEW_TOKENS
    )
)

# KV Cache
print("Benchmarking cached generation...")

cached_time, cached_output = benchmark(
    lambda: model.generate_cached(
        prompt.clone(),
        max_new_tokens=MAX_NEW_TOKENS
    )
)

# Compare outputs
same_output = torch.equal(naive_output, cached_output)

# Metrics
naive_tps = MAX_NEW_TOKENS / (naive_time / 1000)
cached_tps = MAX_NEW_TOKENS / (cached_time / 1000)

speedup = naive_time / cached_time

print("\n========== KV CACHE COMPARISON ==========")

print(f"Prompt length:       {PROMPT_LENGTH}")
print(f"Generated tokens:    {MAX_NEW_TOKENS}")

print("\nNaive Generation:")
print(f"Total time:          {naive_time:.3f} ms")
print(f"Throughput:          {naive_tps:.2f} tokens/sec")

print("\nKV Cached Generation:")
print(f"Total time:          {cached_time:.3f} ms")
print(f"Throughput:          {cached_tps:.2f} tokens/sec")

print("\nPerformance:")
print(f"Speedup:             {speedup:.3f}x")
print(f"Output identical:    {same_output}")

print("=========================================")



# Benchmarking naive generation...
# Benchmarking cached generation...

# ========== KV CACHE COMPARISON ==========
# Prompt length:       8
# Generated tokens:    32

# Naive Generation:
# Total time:          87.245 ms
# Throughput:          366.78 tokens/sec

# KV Cached Generation:
# Total time:          74.019 ms
# Throughput:          432.32 tokens/sec

# Performance:
# Speedup:             1.179x
# Output identical:    True
# =========================================

# - Latency reduction: 15.16%
# - Throughput improvement: 17.87%
# - Output identical: True