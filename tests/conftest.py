"""Shared fixtures: a synthetic trunk with Qwen3 MLP child names.

Imported by the pytest conftest plugin mechanism (no ``sys.path`` hacks).
"""

import torch
import torch.nn as nn


class SynthMLP(nn.Module):
    """Children named exactly like Qwen3 MLP: gate_proj, up_proj, down_proj, act_fn."""

    def __init__(self, d=128, i=256):
        super().__init__()
        self.gate_proj = nn.Linear(d, i, bias=False)
        self.up_proj = nn.Linear(d, i, bias=False)
        self.down_proj = nn.Linear(i, d, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


__all__ = ["SynthMLP"]
