"""Autopoietic token fatigue and the activation-recompute clock (spec §5.3)."""

import contextlib

import torch
from torch import Tensor

# γ**-L is the rescaling factor of the within-chunk trick below; γ=0.99 gives
# 0.99**-1023 ≈ 2.9e4, which still leaves fp32 mantissa to spare.  Bigger
# windows silently eat that budget (0.99**-8900 already overflows fp32).
_MAX_CHUNK = 1024

_RECOMPUTE_DEPTH = 0


def in_recompute() -> bool:
    """True while the current forward pass is a backward recompute replay.

    Activation checkpointing runs a checkpointed region twice: once in the
    forward pass (values discarded) and again during backward.  Autopoietic
    state writes (fatigue EMA, observer windows) must land exactly once per
    step, so they are wrapped in ``if not in_recompute():`` (never the STE math
    itself, which has to be replayed for gradients).
    """
    return _RECOMPUTE_DEPTH > 0


def ckpt_context():
    """``context_fn`` for torch 2.11 activation checkpointing.

    The protocol wants a *callable* that returns a 2-tuple of context-manager
    *instances*, one pair per checkpoint region::

        checkpoint(fn, x, use_reentrant=False, context_fn=ckpt_context)
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False,
                                             "context_fn": ckpt_context})

    The forward context is a no-op; the recompute context, entered only around
    the backward replay, bumps the module-level depth read by
    :func:`in_recompute`.  Depth is a counter, not a flag, so an inner
    checkpoint region exiting cannot clear the guard while an outer replay is
    still running.
    """
    @contextlib.contextmanager
    def _forward():
        yield

    @contextlib.contextmanager
    def _recompute():
        global _RECOMPUTE_DEPTH
        _RECOMPUTE_DEPTH += 1
        try:
            yield
        finally:
            _RECOMPUTE_DEPTH -= 1

    return _forward(), _recompute()


def decayed_cumsum(mask01: Tensor, gamma: float, chunk: int = 512) -> Tensor:
    """Causal exponentially weighted sum along time, chunk-stable in ``T``.

    ``F[t] = Σ_{s<=t} γ^(t-s) · mask01[s]``, i.e. the recurrence
    ``F[t] = γ·F[t-1] + mask[t]`` with ``F[-1] = 0``.  Vectorized as scaled
    ``cumsum`` inside each chunk (rescale by ``γ^-t``, accumulate, rescale back)
    with the last value of a chunk carried into the next, so memory and work are
    ``O(T)`` and results do not depend on ``T`` being a multiple of ``chunk``.

    Args:
        mask01: ``[B, T, N]`` float 0/1 expert-activation mask, fp32 (in fp16
            the ``γ**-i`` rescaling reaches ~3e4 and cumsum accumulates badly).
            Detach it: the fatigue path is not part of the gradient graph.
        gamma: per-token decay, ``0 < gamma <= 1``.
        chunk: time window accumulated per pass, capped at 1024 for fp32 safety.

    Returns:
        ``F`` with the same shape and dtype as ``mask01``.
    """
    if mask01.dim() != 3 or not mask01.is_floating_point():
        # A [B, N] input would broadcast against the [B, L, N] segment instead
        # of raising, and an integer/bool mask would truncate F to 0/1.
        raise ValueError(
            f"mask01 must be a float [B, T, N]; got {mask01.dtype} "
            f"{tuple(mask01.shape)}"
        )
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    chunk = min(chunk, _MAX_CHUNK)
    B, T, N = mask01.shape
    out = torch.empty_like(mask01)
    carry = torch.zeros(B, N, device=mask01.device, dtype=mask01.dtype)
    for t0 in range(0, T, chunk):
        seg = mask01[:, t0:t0 + chunk]                            # b, L, n
        L = seg.shape[1]
        # γ**i and its reciprocal; `seg / g` then `* g` is the scaled cumsum.
        g = torch.pow(gamma, torch.arange(L, device=seg.device, dtype=seg.dtype))
        acc = torch.cumsum(seg / g[:, None], dim=1) * g[:, None]  # fresh history
        decayed = carry.unsqueeze(1) * (g * gamma)[:, None]       # prior chunks
        out[:, t0:t0 + L] = acc + decayed
        carry = out[:, t0 + L - 1]
    return out
