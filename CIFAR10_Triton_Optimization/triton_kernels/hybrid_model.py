import os
import sys
import torch
import torch.nn.functional as F
from torch import nn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from triton_kernels.batch_norm_module import TritonBatchNorm2d
from triton_kernels.conv2d_module import TritonConv2d
from triton_kernels.depthwise_conv2d import triton_depthwise_conv2d

class TritonDepthwiseConv2d(nn.Module):
    def __init__(self, conv, block_size=128, num_warps=1):
        super().__init__()

        assert conv.groups == conv.in_channels
        assert conv.out_channels == conv.in_channels
        assert conv.bias is None
        assert conv.dilation == (1, 1)
        assert conv.kernel_size[0] == conv.kernel_size[1]
        assert conv.stride[0] == conv.stride[1]
        assert conv.padding[0] == conv.padding[1]

        self.stride = conv.stride[0]
        self.padding = conv.padding[0]
        self.block_size = block_size
        self.num_warps = num_warps

        self.register_buffer("weight", conv.weight.detach().clone().contiguous())


    def forward(self, x):
        return triton_depthwise_conv2d(
            x.contiguous(),
            self.weight,
            stride=self.stride,
            padding=self.padding,
            BLOCK_SIZE=self.block_size,
            num_warps=self.num_warps,
        )



def replace_selected_layers(model, batch_norm=False, conv2d_layers=None, depthwise_layers=None):
    """
    Selectively replace MobileNet layers with Triton modules.

    batch_norm:
        Replace all BatchNorm2d layers.

    conv2d_layers:
        List of standard Conv2d layer names.

    depthwise_layers:
        List of depthwise Conv2d layer names.
    """

    model.eval()

    conv2d_layers = conv2d_layers or []
    depthwise_layers = depthwise_layers or []

    # Validate names before modifying the model.
    modules = dict(model.named_modules())

    requested = (conv2d_layers + depthwise_layers)

    if len(requested) != len(set(requested)):
        raise ValueError("Duplicate layer names detected")

    for name in requested:
        if name not in modules:
            raise ValueError(f"Layer not found: {name}")

        layer = modules[name]

        if not isinstance(layer, nn.Conv2d):
            raise TypeError(f"{name} is not Conv2d")

        is_depthwise = (
            layer.groups == layer.in_channels
            and layer.out_channels == layer.in_channels
        )

        if name in depthwise_layers and not is_depthwise:
            raise ValueError(f"{name} is not depthwise Conv2d")

        if name in conv2d_layers and is_depthwise:
            raise ValueError(
                f"{name} is depthwise; use depthwise_layers"
            )

    def get_parent(name):
        parent_name, _, child_name = name.rpartition(".")
        parent = (
            model.get_submodule(parent_name)
            if parent_name else model
        )
        return parent, child_name

    # Replace selected standard Conv2D layers.
    for name in conv2d_layers:
        conv = modules[name]
        parent, child_name = get_parent(name)

        setattr(parent, child_name, TritonConv2d(conv, block_m=128, block_n=16, num_warps=4))

    # Replace selected depthwise Conv2D layers.
    for name in depthwise_layers:
        conv = modules[name]
        parent, child_name = get_parent(name)

        setattr(parent, child_name, TritonDepthwiseConv2d(conv, block_size=128, num_warps=1))

    # Replace BatchNorm layers recursively.
    if batch_norm:
        def replace_bn(module):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.BatchNorm2d):
                    setattr(module, name, TritonBatchNorm2d(child))
                else:
                    replace_bn(child)

        replace_bn(model)

    return model
