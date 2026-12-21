import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from models.tiny_transformer import TinyTransformer


def benchmark(fn, warmup=5, runs=30):

    # Warmup
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    times = []

    for _ in range(runs):

        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        fn()
        end.record()

        torch.cuda.synchronize()

        times.append(start.elapsed_time(end))

    return sum(times) / len(times)


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    torch.manual_seed(42)

    device = "cuda"

    model = TinyTransformer().to(device)
    model.eval()

    prompt = torch.randint(0, 1000, (1, 8), device=device)

    max_new_tokens = 32

    # Correctness check
    with torch.no_grad():

        naive_output = model.generate(prompt.clone(), max_new_tokens)

        dynamic_output = model.generate_cached(prompt.clone(), max_new_tokens)

        static_output = model.generate_static(prompt.clone(), max_new_tokens)

    assert torch.equal(naive_output, dynamic_output)
    assert torch.equal(dynamic_output, static_output)

    print("All generation outputs identical: True\n")

    # Benchmark
    with torch.no_grad():

        naive_time = benchmark(lambda: model.generate(prompt.clone(), max_new_tokens))

        dynamic_time = benchmark(lambda: model.generate_cached(prompt.clone(), max_new_tokens))

        static_time = benchmark(lambda: model.generate_static(prompt.clone(), max_new_tokens))

    results = {
        "Naive": naive_time,
        "Dynamic KV Cache": dynamic_time,
        "Static KV Cache": static_time
    }

    print("========== BENCHMARK RESULTS ==========")

    for name, time_ms in results.items():

        throughput = max_new_tokens / (time_ms / 1000)

        print(f"\n{name}")
        print(f"Total time: {time_ms:.3f} ms")
        print(f"Throughput: {throughput:.2f} tokens/sec")

    print("\n========== SPEEDUP ==========")

    print(f"Dynamic vs Naive: {naive_time / dynamic_time:.3f}x")

    print(f"Static vs Naive: {naive_time / static_time:.3f}x")

    print(f"Static vs Dynamic: {dynamic_time / static_time:.3f}x")


if __name__ == "__main__":
    main()


# All generation outputs identical: True

# ========== BENCHMARK RESULTS ==========

# Naive
# Total time: 65.831 ms
# Throughput: 486.10 tokens/sec

# Dynamic KV Cache
# Total time: 63.727 ms
# Throughput: 502.14 tokens/sec

# Static KV Cache
# Total time: 74.346 ms
# Throughput: 430.42 tokens/sec

# ========== SPEEDUP ==========
# Dynamic vs Naive: 1.033x
# Static vs Naive: 0.885x
# Static vs Dynamic: 0.857x