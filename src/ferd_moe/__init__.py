"""Second-order observation MoE upcycling for Qwen3.8 (ferd-moe)."""

from .autopoietic import ckpt_context, decayed_cumsum, in_recompute
from .block import SecondOrderUpcycledMoeBlock, greedy_stance_repulsion
from .diagnostics import (
    max_win_share,
    mean_pairwise_cosine,
    normalized_entropy,
    per_layer_metrics,
    spectral_norm,
)
from .install import (
    find_decoder_layers,
    full_attention_layer_indices,
    install_second_order_qwen,
    set_dense_only,
)
from .svd_init import (
    build_layer_init,
    fetch_layer_weights,
    fetch_layer_weights_stream,
    load_init,
    orthogonality_report,
    save_init,
)

__all__ = [
    "SecondOrderUpcycledMoeBlock",
    "build_layer_init",
    "ckpt_context",
    "decayed_cumsum",
    "fetch_layer_weights",
    "fetch_layer_weights_stream",
    "find_decoder_layers",
    "full_attention_layer_indices",
    "greedy_stance_repulsion",
    "in_recompute",
    "install_second_order_qwen",
    "load_init",
    "max_win_share",
    "mean_pairwise_cosine",
    "normalized_entropy",
    "orthogonality_report",
    "per_layer_metrics",
    "save_init",
    "set_dense_only",
    "spectral_norm",
]
