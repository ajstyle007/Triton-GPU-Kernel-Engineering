import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch

from models.model import create_model
from triton_kernels.batch_norm_module import replace_batchnorm_with_triton


device = "cuda"

# Load original model
baseline = create_model(num_classes=10).to(device)

checkpoint = torch.load("models/mobilenet_cifar10.pth", map_location=device, weights_only=True)

baseline.load_state_dict(checkpoint)
baseline.eval()

# Create independent hybrid model
import copy
hybrid = copy.deepcopy(baseline)
hybrid = replace_batchnorm_with_triton(hybrid)
hybrid.eval()

# Test input
x = torch.randn(16, 3, 96, 96, device=device)

with torch.inference_mode():
    y_baseline = baseline(x)
    y_hybrid = hybrid(x)

torch.cuda.synchronize()

max_error = (y_baseline - y_hybrid).abs().max().item()
mean_error = (y_baseline - y_hybrid).abs().mean().item()

print("Baseline output shape:", y_baseline.shape)
print("Hybrid output shape:  ", y_hybrid.shape)
print("Maximum error:", max_error)
print("Mean error:", mean_error)

print("Allclose:", torch.allclose(y_baseline, y_hybrid, atol=1e-4, rtol=1e-4))

# Count replaced modules
count = sum(
    1 for module in hybrid.modules()
    if module.__class__.__name__ == "TritonBatchNorm2d"
)

print("Triton BN modules:", count)



# Compare outputs of every BatchNorm layer
baseline_outputs = {}
hybrid_outputs = {}

def save_output(storage, name):
    def hook(module, inputs, output):
        storage[name] = output.detach()
    return hook

baseline_hooks = []
hybrid_hooks = []

for name, module in baseline.named_modules():
    if isinstance(module, torch.nn.BatchNorm2d):
        baseline_hooks.append(
            module.register_forward_hook(
                save_output(baseline_outputs, name)
            )
        )

for name, module in hybrid.named_modules():
    if module.__class__.__name__ == "TritonBatchNorm2d":
        hybrid_hooks.append(
            module.register_forward_hook(
                save_output(hybrid_outputs, name)
            )
        )

with torch.inference_mode():
    baseline(x)
    hybrid(x)

torch.cuda.synchronize()

print("\n--- Layer-wise BN comparison ---")

for name in baseline_outputs:
    a = baseline_outputs[name]
    b = hybrid_outputs[name]

    error = (a - b).abs().max().item()

    print(f"{name:40} max_error={error:.8f}")

for hook in baseline_hooks + hybrid_hooks:
    hook.remove()


# Compare every feature block output

baseline_outputs = {}
hybrid_outputs = {}

def save_baseline(name):
    def hook(module, inputs, output):
        baseline_outputs[name] = output.detach()
    return hook

def save_hybrid(name):
    def hook(module, inputs, output):
        hybrid_outputs[name] = output.detach()
    return hook


handles = []

for i in range(len(baseline.features)):
    handles.append(
        baseline.features[i].register_forward_hook(
            save_baseline(f"features.{i}")
        )
    )

for i in range(len(hybrid.features)):
    handles.append(
        hybrid.features[i].register_forward_hook(
            save_hybrid(f"features.{i}")
        )
    )

x = torch.randn(16, 3, 96, 96, device="cuda")

with torch.inference_mode():
    baseline(x)
    hybrid(x)

for handle in handles:
    handle.remove()

print("\n--- Feature-wise comparison ---")

for name in baseline_outputs:
    a = baseline_outputs[name]
    b = hybrid_outputs[name]

    print(
        f"{name:15} "
        f"max_error={(a-b).abs().max().item():.8f} "
        f"mean_error={(a-b).abs().mean().item():.8f}"
    )


print("="*50)

# Test the first problematic BN layer independently

layer_name = "features.3.block.0.1"

baseline_bn = dict(baseline.named_modules())[layer_name]
hybrid_bn = dict(hybrid.named_modules())[layer_name]

captured = {}

def capture_input(module, inputs):
    captured["x"] = inputs[0].detach()

hook = baseline_bn.register_forward_pre_hook(capture_input)

with torch.inference_mode():
    baseline(torch.randn(16, 3, 96, 96, device="cuda"))

hook.remove()

x = captured["x"]

with torch.inference_mode():
    y_baseline = baseline_bn(x)
    y_triton = hybrid_bn(x)

torch.cuda.synchronize()

print("\n--- Isolated problematic BN ---")
print("Input shape:", x.shape)
print("Input contiguous:", x.is_contiguous())
print("Max error:", (y_baseline - y_triton).abs().max().item())
print("Mean error:", (y_baseline - y_triton).abs().mean().item())
print("Allclose:", torch.allclose(
    y_baseline, y_triton, atol=1e-4, rtol=1e-4
))






# Diagnose convolution input and output

conv_name = "features.3.block.0.0"

base_conv = dict(baseline.named_modules())[conv_name]
hybrid_conv = dict(hybrid.named_modules())[conv_name]

captured = {}

def capture_input(name):
    def hook(module, inputs):
        captured[name] = inputs[0].detach().clone()
    return hook

h1 = base_conv.register_forward_pre_hook(
    capture_input("baseline")
)

h2 = hybrid_conv.register_forward_pre_hook(
    capture_input("hybrid")
)

x = torch.randn(16, 3, 96, 96, device="cuda")

with torch.inference_mode():
    baseline(x)
    hybrid(x)

h1.remove()
h2.remove()

x_base = captured["baseline"]
x_hybrid = captured["hybrid"]

with torch.inference_mode():
    # Same convolution, different inputs
    y_base = base_conv(x_base)
    y_drift = base_conv(x_hybrid)

    # Different convolution modules, same input
    y_same_input = hybrid_conv(x_base)

torch.cuda.synchronize()

print("\n--- Convolution diagnosis ---")

print(
    "Input difference:",
    (x_base - x_hybrid).abs().max().item()
)

print(
    "Output difference (different inputs):",
    (y_base - y_drift).abs().max().item()
)

print(
    "Output difference (same input):",
    (y_base - y_same_input).abs().max().item()
)