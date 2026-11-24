"""The train loop's win-count guard compares two *exact integer* counts.

Why this exists: the GPU smoke run died at step 0 with a guard that printed two
equal-looking numbers — `diag_win_counts` grew by 523776.0 but the 16 forwards
selected 523776.0 — while the true difference, ~6e-4, had crossed the guard's
fixed `1e-3` tolerance.  `diag_win_counts` accumulates integer-valued fp32, so
it is exact; the expected side was reconstructed from the rounded rate
diagnostic `last_mask = mask.mean(dim=(0, 1))` as `float(last_mask.sum()) * T`.
That product is not exact, it is biased low by fp32 truncation in the divide,
and the bias grew with every forward.  `forward` now also publishes the exact
per-expert winner count of that forward (`last_mask_wins`), which is the tensor
that aged the state, so the guard reads integers against integers.
"""

import torch
from torch.utils import checkpoint

from conftest import SynthMLP
from ferd_moe import autopoietic
from ferd_moe.block import SecondOrderUpcycledMoeBlock

D, I, N, R, K = 128, 256, 4, 8, 2
SMALL = dict(d_obs=16, d_attn=16, d_e=16)
T = 1023          # the smoke run's forward length (seq 1024; last token is label)
FORWARDS = 256    # smoke: 16 micro-batches x 16 optimizer steps


def make_block(seed=0):
    torch.manual_seed(seed)
    return SecondOrderUpcycledMoeBlock(
        SynthMLP(d=D, i=I), num_experts=N, rank=R, hidden_size=D,
        intermediate_size=I, top_k=K, **SMALL,
    )


def run_forwards(block, seed=20261120, n=FORWARDS, t=T):
    """Feed ``n`` identical training forwards; return (published, exact).

    ``published`` is what the fixed guard accumulates from the block's
    published integer counts; ``exact`` reconstructs the same numbers from the
    rounded rate diagnostic (``last_mask * T`` rounded back to integers), an
    independent path: fp32 error there is ~1e-4 wins, nowhere near the 0.5
    rounding boundary, while the old guard multiplied *before* rounding.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, t, D, generator=g) * 0.1
    published, exact = torch.zeros(N), torch.zeros(N)
    with torch.no_grad():                     # counting only, no gradients
        for _ in range(n):
            block(x)
            published += block.last_mask_wins
            exact += (block.last_mask * t).round()
    return published, exact


def test_guard_sums_the_exact_integer_wins():
    block = make_block(seed=20261120)
    block.train()                             # autopoietic writes are on
    published, exact = run_forwards(block)

    assert float(published.sum()) > 0.0, "no expert ever won; test is vacuous"
    assert published.dtype == torch.float32
    assert bool((published == published.round()).all()), published
    # Exact equality, not allclose: every value is a whole number well below
    # 2**24, so there is no tolerance to argue about.
    assert torch.equal(published, exact)
    assert torch.equal(block.diag_win_counts, published), (
        "the cumulative counter disagrees with what the guard accumulated"
    )
    # Independent invariant: every token hands its win to exactly top_k experts.
    assert float(published.sum()) == FORWARDS * T * K


def test_old_reconstruction_is_not_lossless():
    """The exact mechanism that aborted the smoke run, in four numbers.

    The old expected side was ``float(last_mask.sum()) * T``: per-expert win
    counts divided by T, rounded to fp32, summed, then scaled back by T.  The
    divide is where information dies and the scale-up amplifies what is left.
    For a plausible skewed outcome the reconstruction is off by 2.4e-4 wins —
    harmless for one forward, but an optimizer step accumulates this over 16
    micro-batches * 16 blocks, so the worst case is ~0.06 against a guard whose
    tolerance is a fixed 1e-3.  How far off depends on the routing histogram:
    measuring this file's own loop, the old side came out 1.1e-2 low for seed
    20261120 and bit-exact for seeds 1 and 99.  That is exactly why the guard
    passed one smoke run and aborted the next at step 0.
    """
    t, counts = 1023, [0, 308, 1599, 139]      # sums to t * top_k
    exact = float(sum(counts))
    old = float(torch.tensor(counts, dtype=torch.float32).div(t).sum()) * t
    assert old != exact, (counts, old)
    assert abs(old - exact) < 1e-3, "single-forward error must look harmless"
    assert abs(old - exact) * 16 * 2 > 1e-3, (
        "one block's error must be able to break a 16-micro-batch step"
    )


def test_last_mask_wins_is_published_every_forward():
    block = make_block(seed=3)
    assert block.last_mask_wins.shape == (N,)
    assert torch.equal(block.last_mask_wins, torch.zeros(N))
    block.eval()                              # diagnostics-only writes (§5.3/dev 7)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 32, D, generator=g) * 0.1
    with torch.no_grad():
        block(x)
    assert float(block.last_mask_wins.sum()) == 32 * K
    assert torch.equal(block.diag_win_counts, torch.zeros(N)), "eval must not age"


def test_last_mask_wins_is_not_persisted():
    block = make_block(seed=4)
    assert "last_mask_wins" in {n for n, _ in block.named_buffers()}
    assert not any("last_mask_wins" in n for n, _ in block.state_dict().items()), (
        "a per-forward diagnostic must never enter adapters.pt or a checkpoint"
    )


def test_checkpoint_replay_republishes_identical_wins():
    """Unconditional publication stays safe under activation checkpointing.

    The write sits outside the §5.3 clock guard on purpose: a backward replay
    overwrites the buffer with the value the forward pass already saw, so the
    buffer can never go stale, and the counter behind it still lands once.
    """
    block = make_block(seed=5)
    block.train()
    g = torch.Generator().manual_seed(6)
    x = torch.randn(1, 48, D, generator=g) * 0.1
    ck = checkpoint.checkpoint(block, x, use_reentrant=False,
                               context_fn=autopoietic.ckpt_context)
    ck.sum().backward()
    wins_ckpt = block.last_mask_wins.clone()
    diag_ckpt = block.diag_win_counts.clone()
    assert float(wins_ckpt.sum()) == 48 * K

    block.reset_autopoietic_state()
    block(x).sum().backward()                  # same forward, no checkpointing
    assert torch.equal(block.last_mask_wins, wins_ckpt)
    assert torch.equal(block.diag_win_counts, diag_ckpt)
