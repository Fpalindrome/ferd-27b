"""Second-order observation MoE upcycling for Qwen3.8 (ferd-moe)."""

from .autopoietic import ckpt_context, decayed_cumsum, in_recompute
from .block import SecondOrderUpcycledMoeBlock, greedy_stance_repulsion
from .install import (
    find_decoder_layers,
    full_attention_layer_indices,
    install_second_order_qwen,
    set_dense_only,
)

__all__ = [
    "SecondOrderUpcycledMoeBlock",
    "ckpt_context",
    "decayed_cumsum",
    "find_decoder_layers",
    "full_attention_layer_indices",
    "greedy_stance_repulsion",
    "in_recompute",
    "install_second_order_qwen",
    "set_dense_only",
]
