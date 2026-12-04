import os
import sys
import torch
from torch import nn
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)


from triton_kernels.conv2d_fp32_tiled import triton_conv2d_fp32_tiled

class TritonConv2d(nn.Module):

    def __init__(self, conv, block_m=128, block_n=16, num_warps=4):
        super().__init__()

        # Only support standard FP32 convolution.
        assert conv.groups == 1
        assert conv.dilation == (1, 1)
        assert conv.padding[0] == conv.padding[1]
        assert conv.stride[0] == conv.stride[1]

        assert conv.bias is None, "Bias is not supported yet"

        self.stride = conv.stride[0]
        self.padding = conv.padding[0]

        self.block_m = block_m
        self.block_n = block_n
        self.num_warps = num_warps

        self.register_buffer("weight", conv.weight.detach().clone().contiguous())

    def forward(self, x):

        return triton_conv2d_fp32_tiled(x.contiguous(), self.weight, stride=self.stride,
                                        padding=self.padding, BLOCK_M=self.block_m, 
                                        BLOCK_N=self.block_n, num_warps=self.num_warps)


def replace_conv2d_with_triton(model, target_name):

    modules = dict(model.named_modules())

    if target_name not in modules:
        raise ValueError(f"Layer not found: {target_name}")

    conv = modules[target_name]

    if not isinstance(conv, nn.Conv2d):
        raise TypeError("Target is not Conv2d")

    replacement = TritonConv2d(conv, block_m=128, block_n=16, num_warps=4)

    parent_name, _, child_name = target_name.rpartition(".")

    parent = model.get_submodule(parent_name) if parent_name else model

    setattr(parent, child_name, replacement)

    return model
