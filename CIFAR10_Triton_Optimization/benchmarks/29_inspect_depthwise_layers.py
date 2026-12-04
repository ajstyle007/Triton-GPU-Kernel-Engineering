import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from torch import nn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.model import create_model

DEVICE = "cuda"
BATCH_SIZE = 16

model = create_model(num_classes=10).to(DEVICE)
model.eval()

hooks = []

def inspect_layer(name):
    def hook(module, inputs, output):
        x = inputs[0]

        print(f"\nLayer: {name}")
        print("Input: ", tuple(x.shape))
        print("Output:", tuple(output.shape))
        print("Weight:", tuple(module.weight.shape))
        print("Stride:", module.stride)
        print("Padding:", module.padding)
        print("Groups:", module.groups)

    return hook


for name, module in model.named_modules():
    if isinstance(module, nn.Conv2d) and module.groups == module.in_channels:
        hooks.append(
            module.register_forward_hook(inspect_layer(name))
        )

x = torch.randn(BATCH_SIZE, 3, 96, 96, device=DEVICE)

with torch.inference_mode():
    model(x)

for hook in hooks:
    hook.remove()