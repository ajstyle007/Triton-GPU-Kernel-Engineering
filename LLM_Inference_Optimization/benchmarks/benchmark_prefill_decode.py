import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
import statistics

from models.tiny_transformer import TinyTransformer


def benchmark(fn, warmup=20, runs=20, iterations=50):

    import statistics

    # Warmup
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    times = []

    for _ in range(runs):

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(iterations):
            fn()

        end.record()

        torch.cuda.synchronize()

        elapsed = start.elapsed_time(end)

        # Average latency per invocation
        times.append(elapsed / iterations)

    return {
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "std": statistics.stdev(times)
    }



def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    device = "cuda"

    model = TinyTransformer().to(device)
    model.eval()

    sequence_lengths = [8, 16, 32, 64, 96, 127]

    print("\n========== PREFILL BENCHMARK ==========")

    for seq_len in sequence_lengths:

        input_ids = torch.randint(0, 1000, (1, seq_len), device=device)

        with torch.inference_mode():

            result = benchmark(lambda: model(input_ids, use_cache=True))

        print(
            f"Length: {seq_len:3d} | "
            f"Mean: {result['mean']:.4f} ms | "
            f"Median: {result['median']:.4f} ms | "
            f"Std: {result['std']:.4f} ms"
        )

    print("\n========== DECODE BENCHMARK ==========")

    for seq_len in sequence_lengths:

        input_ids = torch.randint(0, 1000, (1, seq_len), device=device)

        next_token = torch.randint(0, 1000, (1, 1), device=device)

        with torch.inference_mode():

            # Prepare cache outside the timed region
            _, past_key_values = model(input_ids, use_cache=True)

            result = benchmark(
                lambda: model(next_token, past_key_values=past_key_values, use_cache=True))

        print(
            f"Context: {seq_len:3d} | "
            f"Mean: {result['mean']:.4f} ms | "
            f"Median: {result['median']:.4f} ms | "
            f"Std: {result['std']:.4f} ms"
        )


if __name__ == "__main__":
    main()
