# What does MLP do?
# Attention helps tokens exchange information.
# MLP processes and transforms the information inside each token's representation.
# We'll use SwiGLU, which is used in modern decoder-only architectures.

import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):

    def __init__(self, hidden_dim=128, intermediate_dim=512):

        super().__init__()

        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)

        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)

        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)


    def forward(self, x):

        # Gate projection
        gate = self.gate_proj(x)

        # Up projection
        up = self.up_proj(x)

        # SiLU activation + element-wise multiplication
        hidden = F.silu(gate) * up

        # Down projection
        output = self.down_proj(hidden)

        return output
