import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch

from models.tiny_transformer import TinyTransformer

DEVICE = "cuda"

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

model = TinyTransformer().to(DEVICE)
model.eval()

prompt = torch.randint(0, 1000, (1, 8), device=DEVICE)

# Initial prefill
with torch.no_grad():
    cached_logits, past_key_values = model(
        prompt,
        use_cache=True
    )

    full_sequence = prompt.clone()

    print("Initial cache:")
    for i, (k, v) in enumerate(past_key_values):
        print(f"Layer {i}: K={k.shape}, V={v.shape}")

    max_error = 0.0

    # Compare cached and full-context inference
    for step in range(5):

        reference_logits = model(full_sequence)[:, -1, :]
        current_cached_logits = cached_logits[:, -1, :]

        error = (
            reference_logits - current_cached_logits
        ).abs().max().item()

        max_error = max(max_error, error)

        print(f"Step {step + 1}: max error = {error:.8f}")

        torch.testing.assert_close(
            current_cached_logits,
            reference_logits,
            rtol=1e-4,
            atol=1e-5
        )

        next_token = torch.argmax(
            current_cached_logits,
            dim=-1,
            keepdim=True
        )

        full_sequence = torch.cat(
            [full_sequence, next_token],
            dim=1
        )

        if step < 4:
            cached_logits, past_key_values = model(
                next_token,
                past_key_values=past_key_values,
                use_cache=True
            )

print("\nKV Cache correctness: PASSED")
print("Maximum logit error:", max_error)
