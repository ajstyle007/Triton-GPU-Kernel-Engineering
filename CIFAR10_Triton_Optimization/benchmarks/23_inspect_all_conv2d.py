import os
import sys
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model

DEVICE = "cuda"
BATCH_SIZE = 16

model = create_model(num_classes=10).to(DEVICE)
model.eval()

x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)

print("\n========== ALL CONV2D LAYERS ==========\n")

hooks = []

def inspect_layer(name):
    def hook(module, inputs, output):
        x_in = inputs[0]
        print(
            f"{name:35s} | "
            f"Input: {str(tuple(x_in.shape)):22s} | "
            f"Output: {str(tuple(output.shape)):22s} | "
            f"Kernel: {module.kernel_size} | "
            f"Groups: {module.groups}"
        )
    return hook

for name, module in model.named_modules():
    if isinstance(module, nn.Conv2d):
        hooks.append(
            module.register_forward_hook(inspect_layer(name))
        )

with torch.inference_mode():
    model(x)

for hook in hooks:
    hook.remove()
