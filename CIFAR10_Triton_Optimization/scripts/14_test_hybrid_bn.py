import sys
import copy
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn

from models.model import create_model
from triton_kernels.batch_norm_module import replace_batchnorm_with_triton


device = "cuda"

# 1. Load baseline model
baseline = create_model(num_classes=10).to(device)

checkpoint = torch.load(
    ROOT_DIR / "models" / "mobilenet_cifar10.pth",
    map_location=device,
    weights_only=True
)

baseline.load_state_dict(checkpoint)
baseline.eval()

# 2. Create two independent copies
control = copy.deepcopy(baseline).eval()

hybrid = copy.deepcopy(baseline)
hybrid = replace_batchnorm_with_triton(hybrid)
hybrid.eval()

# 3. Use exactly the same input for all three models
torch.manual_seed(42)
x = torch.randn(16, 3, 96, 96, device=device)


# 4. Capture feature and BN outputs
def run_and_capture(model):
    captured = {}
    handles = []

    for name, module in model.named_modules():

        if name.startswith("features.") and (
            name.count(".") == 1
            or isinstance(module, nn.BatchNorm2d)
            or module.__class__.__name__ == "TritonBatchNorm2d"
        ):

            def hook(mod, inputs, output, key=name):
                if isinstance(output, torch.Tensor):
                    captured[key] = output.detach().clone()

            handles.append(module.register_forward_hook(hook))

    with torch.inference_mode():
        output = model(x)

    torch.cuda.synchronize()

    for handle in handles:
        handle.remove()

    return output.detach(), captured


# 5. Run all three models
print("Running PyTorch baseline...")
y_base, base_intermediate = run_and_capture(baseline)

print("Running PyTorch control...")
y_control, control_intermediate = run_and_capture(control)

print("Running Triton hybrid...")
y_hybrid, hybrid_intermediate = run_and_capture(hybrid)


# 6. Comparison helper
def compare(a, b):
    diff = (a - b).abs()

    return diff.max().item(), diff.mean().item()


print("\n========== FINAL OUTPUT COMPARISON ==========")

for name, output in [
    ("PyTorch control", y_control),
    ("Triton hybrid", y_hybrid)
]:
    max_err, mean_err = compare(y_base, output)

    print(f"\nBaseline vs {name}")
    print("Max error:", max_err)
    print("Mean error:", mean_err)
    print(
        "Allclose:",
        torch.allclose(y_base, output, atol=1e-4, rtol=1e-4)
    )


# 7. Feature-wise comparison
print("\n========== FEATURE-WISE COMPARISON ==========")

for name in base_intermediate:

    if name.count(".") != 1:
        continue

    print(f"\n{name}")

    for label, outputs in [
        ("Control", control_intermediate),
        ("Hybrid", hybrid_intermediate)
    ]:

        max_err, mean_err = compare(
            base_intermediate[name],
            outputs[name]
        )

        print(
            f"{label:10} "
            f"max={max_err:.8f} "
            f"mean={mean_err:.8f}"
        )


# 8. BN-wise comparison
print("\n========== BATCHNORM-WISE COMPARISON ==========")

for name in base_intermediate:

    if name not in hybrid_intermediate:
        continue

    if name not in control_intermediate:
        continue

    base_module = dict(baseline.named_modules())[name]

    if not (
        isinstance(base_module, nn.BatchNorm2d)
    ):
        continue

    max_control, mean_control = compare(
        base_intermediate[name],
        control_intermediate[name]
    )

    max_hybrid, mean_hybrid = compare(
        base_intermediate[name],
        hybrid_intermediate[name]
    )

    print(
        f"{name:40} "
        f"Control={max_control:.8f} | "
        f"Hybrid={max_hybrid:.8f}"
    )


print("\nTriton BN modules:", sum(
    1 for module in hybrid.modules()
    if module.__class__.__name__ == "TritonBatchNorm2d"
))

print("\nDiagnostic completed.")
