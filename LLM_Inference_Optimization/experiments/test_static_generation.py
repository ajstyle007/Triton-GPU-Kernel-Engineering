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

    input_ids = torch.randint(0, 1000, (1, 8), device=device)

    max_new_tokens = 32

    with torch.no_grad():

        dynamic_output = model.generate_cached(input_ids.clone(), max_new_tokens=max_new_tokens)

        static_output = model.generate_static(input_ids.clone(), max_new_tokens=max_new_tokens)

    print("Dynamic output shape:", dynamic_output.shape)
    print("Static output shape:", static_output.shape)

    print("Outputs identical:", torch.equal(dynamic_output, static_output))

    assert torch.equal(dynamic_output, static_output)

    print("\nStatic generation correctness: PASSED")


if __name__ == "__main__":
    main()
