"""Second-order observation MoE upcycling for Qwen3.8 (ferd-moe)."""

from .autopoietic import ckpt_context, decayed_cumsum, in_recompute
from .block import SecondOrderUpcycledMoeBlock, greedy_stance_repulsion

__all__ = [
    "SecondOrderUpcycledMoeBlock",
    "ckpt_context",
    "decayed_cumsum",
    "greedy_stance_repulsion",
    "in_recompute",
]
