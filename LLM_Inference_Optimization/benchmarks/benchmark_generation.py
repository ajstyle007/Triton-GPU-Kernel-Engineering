import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import time
import torch

from models.tiny_transformer import TinyTransformer

# Configuration
DEVICE = "cuda"
PROMPT_LENGTH = 8
MAX_NEW_TOKENS = 32
WARMUP_RUNS = 2
BENCHMARK_RUNS = 5

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

model = TinyTransformer().to(DEVICE)
model.eval()

prompt = torch.randint(0, 1000, (1, PROMPT_LENGTH), device=DEVICE)

# Warmup
print("Warming up...")
for _ in range(WARMUP_RUNS):
    _ = model.generate(prompt.clone(), max_new_tokens=MAX_NEW_TOKENS)

torch.cuda.synchronize()

# Memory baseline
baseline_memory = torch.cuda.memory_allocated(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)

# Benchmark
times = []

print("Benchmarking...")
for _ in range(BENCHMARK_RUNS):
    torch.cuda.synchronize()
    start = time.perf_counter()

    output = model.generate(prompt.clone(), max_new_tokens=MAX_NEW_TOKENS)

    torch.cuda.synchronize()
    end = time.perf_counter()

    times.append(end - start)

# Metrics
avg_time = sum(times) / len(times)
tokens_per_second = MAX_NEW_TOKENS / avg_time
latency_per_token = avg_time / MAX_NEW_TOKENS * 1000

peak_memory = torch.cuda.max_memory_allocated(DEVICE)
memory_delta = peak_memory - baseline_memory

print("\n========== NAIVE GENERATION BENCHMARK ==========")
print(f"Prompt length:          {PROMPT_LENGTH}")
print(f"Generated tokens:       {MAX_NEW_TOKENS}")
print(f"Output sequence length: {output.shape[1]}")
print(f"Average total time:     {avg_time * 1000:.3f} ms")
print(f"Average token latency:  {latency_per_token:.3f} ms")
print(f"Throughput:             {tokens_per_second:.2f} tokens/sec")
print(f"Baseline GPU memory:    {baseline_memory / 1024**2:.2f} MB")
print(f"Peak GPU memory:        {peak_memory / 1024**2:.2f} MB")
print(f"Additional peak memory: {memory_delta / 1024**2:.2f} MB")
print("================================================")
