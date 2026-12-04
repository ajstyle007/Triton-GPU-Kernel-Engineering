import os, sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn

from models.model import create_model

model = create_model().cuda().eval()

def hook_fn(name):
    def hook(module, inputs, output):
        x = inputs[0]
        print(
            f"{name:45} "
            f"Input: {tuple(x.shape)} "
            f"Output: {tuple(output.shape)}"
        )
    return hook

hooks = []

for name, module in model.named_modules():

    if isinstance(module, nn.Conv2d):
        if module.groups == module.in_channels:
            conv_type = "DEPTHWISE"
        elif module.kernel_size == (1, 1):
            conv_type = "POINTWISE"
        else:
            conv_type = "STANDARD"

        print(
            f"{name:40} "
            f"{conv_type:10} "
            f"in={module.in_channels:3} "
            f"out={module.out_channels:3} "
            f"kernel={module.kernel_size} "
            f"stride={module.stride} "
            f"padding={module.padding} "
            f"groups={module.groups}"
        )

    elif isinstance(module, nn.BatchNorm2d):
        print(
            f"{name:40} BATCHNORM "
            f"channels={module.num_features} "
            f"eps={module.eps}"
        )

x = torch.randn(16, 3, 96, 96, device="cuda")

with torch.inference_mode():
    model(x)

for hook in hooks:
    hook.remove()



# features.0.0                                  Input: (1, 3, 96, 96) Output: (1, 16, 48, 48)
# features.0.1                                  Input: (1, 16, 48, 48) Output: (1, 16, 48, 48)
# features.1.block.0.0                          Input: (1, 16, 48, 48) Output: (1, 16, 24, 24)
# features.1.block.0.1                          Input: (1, 16, 24, 24) Output: (1, 16, 24, 24)
# features.1.block.1.fc1                        Input: (1, 16, 1, 1) Output: (1, 8, 1, 1)
# features.1.block.1.fc2                        Input: (1, 8, 1, 1) Output: (1, 16, 1, 1)
# features.1.block.2.0                          Input: (1, 16, 24, 24) Output: (1, 16, 24, 24)
# features.1.block.2.1                          Input: (1, 16, 24, 24) Output: (1, 16, 24, 24)
# features.2.block.0.0                          Input: (1, 16, 24, 24) Output: (1, 72, 24, 24)
# features.2.block.0.1                          Input: (1, 72, 24, 24) Output: (1, 72, 24, 24)
# features.2.block.1.0                          Input: (1, 72, 24, 24) Output: (1, 72, 12, 12)
# features.2.block.1.1                          Input: (1, 72, 12, 12) Output: (1, 72, 12, 12)
# features.2.block.2.0                          Input: (1, 72, 12, 12) Output: (1, 24, 12, 12)
# features.2.block.2.1                          Input: (1, 24, 12, 12) Output: (1, 24, 12, 12)
# features.3.block.0.0                          Input: (1, 24, 12, 12) Output: (1, 88, 12, 12)
# features.3.block.0.1                          Input: (1, 88, 12, 12) Output: (1, 88, 12, 12)
# features.3.block.1.0                          Input: (1, 88, 12, 12) Output: (1, 88, 12, 12)
# features.3.block.1.1                          Input: (1, 88, 12, 12) Output: (1, 88, 12, 12)
# features.3.block.2.0                          Input: (1, 88, 12, 12) Output: (1, 24, 12, 12)
# features.3.block.2.1                          Input: (1, 24, 12, 12) Output: (1, 24, 12, 12)
# features.4.block.0.0                          Input: (1, 24, 12, 12) Output: (1, 96, 12, 12)
# features.4.block.0.1                          Input: (1, 96, 12, 12) Output: (1, 96, 12, 12)
# features.4.block.1.0                          Input: (1, 96, 12, 12) Output: (1, 96, 6, 6)
# features.4.block.1.1                          Input: (1, 96, 6, 6) Output: (1, 96, 6, 6)
# features.4.block.2.fc1                        Input: (1, 96, 1, 1) Output: (1, 24, 1, 1)
# features.4.block.2.fc2                        Input: (1, 24, 1, 1) Output: (1, 96, 1, 1)
# features.4.block.3.0                          Input: (1, 96, 6, 6) Output: (1, 40, 6, 6)
# features.4.block.3.1                          Input: (1, 40, 6, 6) Output: (1, 40, 6, 6)
# features.5.block.0.0                          Input: (1, 40, 6, 6) Output: (1, 240, 6, 6)
# features.5.block.0.1                          Input: (1, 240, 6, 6) Output: (1, 240, 6, 6)
# features.5.block.1.0                          Input: (1, 240, 6, 6) Output: (1, 240, 6, 6)
# features.5.block.1.1                          Input: (1, 240, 6, 6) Output: (1, 240, 6, 6)
# features.5.block.2.fc1                        Input: (1, 240, 1, 1) Output: (1, 64, 1, 1)
# features.5.block.2.fc2                        Input: (1, 64, 1, 1) Output: (1, 240, 1, 1)
# features.5.block.3.0                          Input: (1, 240, 6, 6) Output: (1, 40, 6, 6)
# features.5.block.3.1                          Input: (1, 40, 6, 6) Output: (1, 40, 6, 6)
# features.6.block.0.0                          Input: (1, 40, 6, 6) Output: (1, 240, 6, 6)
# features.6.block.0.1                          Input: (1, 240, 6, 6) Output: (1, 240, 6, 6)
# features.6.block.1.0                          Input: (1, 240, 6, 6) Output: (1, 240, 6, 6)
# features.6.block.1.1                          Input: (1, 240, 6, 6) Output: (1, 240, 6, 6)
# features.6.block.2.fc1                        Input: (1, 240, 1, 1) Output: (1, 64, 1, 1)
# features.6.block.2.fc2                        Input: (1, 64, 1, 1) Output: (1, 240, 1, 1)
# features.6.block.3.0                          Input: (1, 240, 6, 6) Output: (1, 40, 6, 6)
# features.6.block.3.1                          Input: (1, 40, 6, 6) Output: (1, 40, 6, 6)
# features.7.block.0.0                          Input: (1, 40, 6, 6) Output: (1, 120, 6, 6)
# features.7.block.0.1                          Input: (1, 120, 6, 6) Output: (1, 120, 6, 6)
# features.7.block.1.0                          Input: (1, 120, 6, 6) Output: (1, 120, 6, 6)
# features.7.block.1.1                          Input: (1, 120, 6, 6) Output: (1, 120, 6, 6)
# features.7.block.2.fc1                        Input: (1, 120, 1, 1) Output: (1, 32, 1, 1)
# features.7.block.2.fc2                        Input: (1, 32, 1, 1) Output: (1, 120, 1, 1)
# features.7.block.3.0                          Input: (1, 120, 6, 6) Output: (1, 48, 6, 6)
# features.7.block.3.1                          Input: (1, 48, 6, 6) Output: (1, 48, 6, 6)
# features.8.block.0.0                          Input: (1, 48, 6, 6) Output: (1, 144, 6, 6)
# features.8.block.0.1                          Input: (1, 144, 6, 6) Output: (1, 144, 6, 6)
# features.8.block.1.0                          Input: (1, 144, 6, 6) Output: (1, 144, 6, 6)
# features.8.block.1.1                          Input: (1, 144, 6, 6) Output: (1, 144, 6, 6)
# features.8.block.2.fc1                        Input: (1, 144, 1, 1) Output: (1, 40, 1, 1)
# features.8.block.2.fc2                        Input: (1, 40, 1, 1) Output: (1, 144, 1, 1)
# features.8.block.3.0                          Input: (1, 144, 6, 6) Output: (1, 48, 6, 6)
# features.8.block.3.1                          Input: (1, 48, 6, 6) Output: (1, 48, 6, 6)
# features.9.block.0.0                          Input: (1, 48, 6, 6) Output: (1, 288, 6, 6)
# features.9.block.0.1                          Input: (1, 288, 6, 6) Output: (1, 288, 6, 6)
# features.9.block.1.0                          Input: (1, 288, 6, 6) Output: (1, 288, 3, 3)
# features.9.block.1.1                          Input: (1, 288, 3, 3) Output: (1, 288, 3, 3)
# features.9.block.2.fc1                        Input: (1, 288, 1, 1) Output: (1, 72, 1, 1)
# features.9.block.2.fc2                        Input: (1, 72, 1, 1) Output: (1, 288, 1, 1)
# features.9.block.3.0                          Input: (1, 288, 3, 3) Output: (1, 96, 3, 3)
# features.9.block.3.1                          Input: (1, 96, 3, 3) Output: (1, 96, 3, 3)
# features.10.block.0.0                         Input: (1, 96, 3, 3) Output: (1, 576, 3, 3)
# features.10.block.0.1                         Input: (1, 576, 3, 3) Output: (1, 576, 3, 3)
# features.10.block.1.0                         Input: (1, 576, 3, 3) Output: (1, 576, 3, 3)
# features.10.block.1.1                         Input: (1, 576, 3, 3) Output: (1, 576, 3, 3)
# features.10.block.2.fc1                       Input: (1, 576, 1, 1) Output: (1, 144, 1, 1)
# features.10.block.2.fc2                       Input: (1, 144, 1, 1) Output: (1, 576, 1, 1)
# features.10.block.3.0                         Input: (1, 576, 3, 3) Output: (1, 96, 3, 3)
# features.10.block.3.1                         Input: (1, 96, 3, 3) Output: (1, 96, 3, 3)
# features.11.block.0.0                         Input: (1, 96, 3, 3) Output: (1, 576, 3, 3)
# features.11.block.0.1                         Input: (1, 576, 3, 3) Output: (1, 576, 3, 3)
# features.11.block.1.0                         Input: (1, 576, 3, 3) Output: (1, 576, 3, 3)
# features.11.block.1.1                         Input: (1, 576, 3, 3) Output: (1, 576, 3, 3)
# features.11.block.2.fc1                       Input: (1, 576, 1, 1) Output: (1, 144, 1, 1)
# features.11.block.2.fc2                       Input: (1, 144, 1, 1) Output: (1, 576, 1, 1)
# features.11.block.3.0                         Input: (1, 576, 3, 3) Output: (1, 96, 3, 3)
# features.11.block.3.1                         Input: (1, 96, 3, 3) Output: (1, 96, 3, 3)
# features.12.0                                 Input: (1, 96, 3, 3) Output: (1, 576, 3, 3)
# features.12.1                                 Input: (1, 576, 3, 3) Output: (1, 576, 3, 3)