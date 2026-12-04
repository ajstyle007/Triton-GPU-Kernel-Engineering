import os, sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn

from triton_kernels.batch_norm import triton_batch_norm

class TritonBatchNorm2d(nn.Module):
    def __init__(self, bn):
        super().__init__()

        assert not bn.training
        assert bn.track_running_stats
        assert bn.affine

        self.num_features = bn.num_features
        self.eps = bn.eps

        self.register_buffer(
            "mean", bn.running_mean.detach().clone()
        )

        self.register_buffer(
            "invstd",
            torch.rsqrt(bn.running_var.detach() + bn.eps)
        )

        self.register_buffer(
            "weight", bn.weight.detach().clone()
        )

        self.register_buffer(
            "bias", bn.bias.detach().clone()
        )

        self.eval()

    def forward(self, x):
        return triton_batch_norm(
            x,
            self,
            self.mean,
            self.invstd,
            self.weight,
            self.bias
        )


def replace_batchnorm_with_triton(model):
    model.eval()

    for name, child in list(model.named_children()):

        if isinstance(child, nn.BatchNorm2d):
            setattr(model, name, TritonBatchNorm2d(child))

        else:
            replace_batchnorm_with_triton(child)

    return model