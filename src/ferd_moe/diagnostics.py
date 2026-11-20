"""Pure specialization metrics for second-order MoE layers (spec §8 diagnostics).

Torch-only: no block import at runtime (the block dependency is ``TYPE_CHECKING``
for the type hint only), so scripts and Tasks 8/9 can feed plain aggregated
tensors.  All metrics compute in float64 and return Python floats, keeping the
JSONL logs and heatmap reports dtype-independent.
"""

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .block import SecondOrderUpcycledMoeBlock

__all__ = [
    "max_win_share",
    "mean_pairwise_cosine",
    "normalized_entropy",
    "per_layer_metrics",
    "spectral_norm",
]


def normalized_entropy(win_counts: Tensor) -> float:
    """Shannon entropy in **bits** (base-2), normalized by ``log2 N``.

    ``H = -sum p log2 p`` on ``p = counts / sum(counts)``, so a uniform
    distribution is exactly 1.0 and a one-hot pick is 0.0.  Sum-0 counts have
    no distribution to measure -> 0.0; likewise ``N <= 1`` (``log2 1 = 0``
    would divide by zero).
    """
    counts = win_counts.detach().reshape(-1).double()
    total = counts.sum()
    n = counts.numel()
    if total <= 0 or n <= 1:
        return 0.0
    p = counts / total
    nz = p[p > 0]
    return float(-(nz * nz.log2()).sum() / torch.log2(torch.tensor(float(n))))


def max_win_share(win_counts: Tensor) -> float:
    """Fraction of hard-mask wins held by the most-used expert (0.0 if none)."""
    counts = win_counts.detach().reshape(-1).double()
    total = counts.sum()
    if total <= 0:
        return 0.0
    return float(counts.max() / total)


def mean_pairwise_cosine(stances: Tensor) -> float:
    """Mean off-diagonal entry of the stance Gram matrix (rows L2-normalized).

    Measures expert-stance collapse: ~1.0 means every expert argues the same
    direction.  A zero row has no direction, so its cosines count as 0.
    Fewer than two rows have no pairs -> 0.0.
    """
    st = stances.detach().to(dtype=torch.float64)
    n = st.shape[0]
    if n < 2:
        return 0.0
    # clamp_min keeps zero rows finite: 0 / tiny == 0, so their cosines count as 0.
    unit = st / st.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
    gram = unit @ unit.T
    return float((gram.sum() - gram.diagonal().sum()) / (n * (n - 1)))


def spectral_norm(r_mem: Tensor) -> float:
    """Largest singular value of the relational memory ``[N, N]``."""
    return float(torch.linalg.norm(r_mem.detach().to(dtype=torch.float64), 2))


def per_layer_metrics(block: "SecondOrderUpcycledMoeBlock") -> dict:
    """Snapshot one block's specialization state for the per-step log.

    Reads only ``diag_win_counts`` / ``ema_win`` / ``rel_mem``; the tensors are
    returned as detached copies so callers may aggregate freely, the floats
    are plain Python floats.
    """
    win_counts = block.diag_win_counts.clone().detach()
    return {
        "win_counts": win_counts,
        "H": normalized_entropy(win_counts),
        "max_share": max_win_share(win_counts),
        "ema_win": block.ema_win.clone().detach(),
        "rel_mem_spec": spectral_norm(block.rel_mem),
    }
