"""Shared fixtures: a synthetic trunk and a synthetic Qwen3-shaped model.

Imported by the pytest conftest plugin mechanism (no ``sys.path`` hacks).
"""

from types import SimpleNamespace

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


class SynthDecoderLayer(nn.Module):
    """MLP-only stand-in for a Qwen3 decoder layer; installer targets ``.mlp``."""

    def __init__(self, d=128, i=256):
        super().__init__()
        self.mlp = SynthMLP(d=d, i=i)

    def forward(self, x):
        return self.mlp(x)


class SynthInnerModel(nn.Module):
    """The ``model`` child of a HF causal-LM: decoder layers in ``.layers``."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)


# Qwen3 hybrid layout: one full-attention layer per ``full_attention_interval``.
_LAYER_TYPE_CYCLE = ("linear_attention", "linear_attention", "linear_attention", "full_attention")


class SynthQwen(nn.Module):
    """Toy causal-LM shaped for ``ferd_moe.install``: ``.config`` + ``model.layers``.

    ``forward`` runs only the MLPs, in order, so an installed block is on the
    live path (``[B, T, hidden]`` in and out).  Float32 everywhere.
    """

    def __init__(self, num_hidden_layers=8, hidden_size=128, intermediate_size=256,
                 layer_types=None, full_attention_interval=4):
        super().__init__()
        if layer_types is None:
            cycle = _LAYER_TYPE_CYCLE * ((num_hidden_layers + len(_LAYER_TYPE_CYCLE) - 1) // len(_LAYER_TYPE_CYCLE))
            layer_types = list(cycle[:num_hidden_layers])
        self.config = SimpleNamespace(
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            layer_types=layer_types,
            full_attention_interval=full_attention_interval,
        )
        self.model = SynthInnerModel(
            [SynthDecoderLayer(d=hidden_size, i=intermediate_size) for _ in range(num_hidden_layers)]
        )

    def forward(self, x):
        for layer in self.model.layers:
            x = layer.mlp(x)
        return x


__all__ = ["SynthDecoderLayer", "SynthInnerModel", "SynthMLP", "SynthQwen"]
