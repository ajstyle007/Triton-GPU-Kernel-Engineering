import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from models.tiny_transformer import TinyTransformer


def main():

    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = TinyTransformer().to(device)
    model.eval()

    batch_size = 1
    prompt_len = 8
    max_new_tokens = 5
    max_cache_len = 128

    input_ids = torch.randint(0, 1000, (batch_size, prompt_len), device=device)

    # Full-context reference
    with torch.no_grad():
        reference_logits = model(input_ids)

    # Allocate static cache
    static_cache = model.allocate_static_cache(batch_size=batch_size, max_cache_len=max_cache_len)

    # PREFILL
    with torch.no_grad():
        logits, static_cache = model(input_ids, past_key_values=static_cache, use_cache=True,
                                     cache_position=0, static_cache=True)

    print("Initial static cache:")

    for i, (k, v) in enumerate(static_cache):
        print(f"Layer {i}: K={k.shape}, V={v.shape}")

    # Compare prefill logits
    prefill_error = (reference_logits - logits).abs().max().item()

    print(f"\nPrefill max error: {prefill_error:.8f}")

    assert torch.allclose(reference_logits, logits, rtol=1e-4, atol=1e-5)

    # Incremental decoding
    current_position = prompt_len

    with torch.no_grad():

        for step in range(max_new_tokens):

            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

            if step < max_new_tokens - 1:

                logits, static_cache = model(next_token, past_key_values=static_cache, use_cache=True,
                    cache_position=current_position, static_cache=True)

                current_position += 1

                # Compare cached decode against full-context forward
                full_context = torch.cat(
                    [input_ids, torch.empty(
                        (batch_size, 0),
                        dtype=torch.long,
                        device=device
                    )],
                    dim=1
                )

                # Build the actual sequence so far
                if step == 0:
                    generated_ids = next_token
                else:
                    generated_ids = torch.cat(
                        [generated_ids, next_token],
                        dim=1
                    )

                full_sequence = torch.cat(
                    [input_ids, generated_ids],
                    dim=1
                )

                reference = model(full_sequence)[:, -1:, :]
                error = (reference - logits).abs().max().item()

                print(f"Step {step + 1}: max error = {error:.8f}")

                assert torch.allclose(
                    reference,
                    logits,
                    rtol=1e-4,
                    atol=1e-5
                )

    print("\nStatic KV Cache correctness: PASSED")


if __name__ == "__main__":
    main()
