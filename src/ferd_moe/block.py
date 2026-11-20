"""Second-order observation MoE block: greedy stance-repulsion top-k (spec §5.2)."""

import torch
import torch.nn.functional as F
from torch import Tensor


def greedy_stance_repulsion(
    scores: Tensor,
    stances_l2: Tensor,
    k: int,
    lam_r: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Router-free greedy top-k selection with stance-repulsion (spec §5.2).

    Vectorized over ``(B, T)``; the only loop runs ``k`` times (no Python loop
    over tokens).  Repeatedly takes the argmax of ``scores + penalty``, records
    the pick in the hard mask, then pushes down every expert whose stance is
    cosine-redundant with the picked one: ``penalty -= lam_r * cos(Ŝ, Ŝ_j)``.

    Args:
        scores: ``[B, T, N]`` fp32 expert logits (priors already added).
        stances_l2: ``[B, T, N, d]`` L2-row-normalized observer stances.
        k: number of experts to select, ``1 <= k <= N``.
        lam_r: redundancy-penalty weight (spec §11 default 1.0).

    Returns:
        ``(mask, votes_hard)``: ``mask`` is ``[B, T, N]`` float 0/1 with exactly
        ``k`` ones per token (ties broken deterministically by lowest index);
        ``votes_hard`` is ``softmax(scores + penalty)`` renormalized over the
        selected experts, exactly zero elsewhere.
    """
    if scores.dim() != 3:
        raise ValueError(f"scores must be [B, T, N]; got {tuple(scores.shape)}")
    N = scores.shape[-1]
    if not 1 <= k <= N:
        raise ValueError(f"k must be in [1, N={N}], got {k}")
    if stances_l2.dim() != 4 or stances_l2.shape[:3] != scores.shape:
        # A mis-shaped stance tensor would broadcast against [B, T, N] instead
        # of raising, silently scoring the wrong experts.
        raise ValueError(
            f"stances_l2 must be [B, T, N, d] matching scores "
            f"{tuple(scores.shape)}; got {tuple(stances_l2.shape)}"
        )
    idx = torch.arange(N, device=scores.device, dtype=scores.dtype)
    penalty = torch.zeros_like(scores)
    mask = torch.zeros_like(scores)
    for _ in range(k):
        # -1e-9*idx: deterministic lowest-index tie-break.  Already-picked
        # experts are pushed far below any real score so each token always
        # gains a distinct expert (mask.sum(-1) == k).
        cand = scores + penalty - 1e-9 * idx - 1e9 * mask
        oh = F.one_hot(cand.argmax(dim=-1), N).to(scores.dtype)
        mask = mask + oh
        picked = (stances_l2 * oh.unsqueeze(-1)).sum(-2)          # [B, T, d]
        cos = (stances_l2 @ picked.unsqueeze(-1)).squeeze(-1)     # [B, T, N]
        penalty = penalty - lam_r * cos
    votes = torch.softmax(scores + penalty, dim=-1) * mask
    return mask, votes / votes.sum(-1, keepdim=True).clamp_min(1e-12)
