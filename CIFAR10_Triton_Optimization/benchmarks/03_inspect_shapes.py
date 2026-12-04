import os
import sys
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model

DEVICE = "cuda"
BATCH_SIZE = 16

model = create_model(num_classes=10).to(DEVICE)

checkpoint = os.path.join(BASE_DIR, "models", "mobilenet_cifar10.pth")

model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))

model.eval()

# Capture BatchNorm and activation shapes
hooks = []

def inspect_layer(name):
    def hook(module, inputs, output):
        if isinstance(output, torch.Tensor):
            print(f"{name:45} {tuple(output.shape)}")
    return hook

for name, module in model.named_modules():
    if isinstance(module, (torch.nn.BatchNorm2d,
                           torch.nn.Hardswish,
                           torch.nn.ReLU)):
        hooks.append(
            module.register_forward_hook(inspect_layer(name))
        )

x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)

with torch.inference_mode():
    model(x)

for hook in hooks:
    hook.remove()
