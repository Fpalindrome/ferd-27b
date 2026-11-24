"""`ferd_moe.diagnostics`: specialization metrics (entropy, share, cosine, spec norm)."""

import pytest
import torch
from conftest import SynthMLP

from ferd_moe import (
    SecondOrderUpcycledMoeBlock,
    max_win_share,
    mean_pairwise_cosine,
    normalized_entropy,
    per_layer_metrics,
    spectral_norm,
)

# ---------------------------------------------------------------- normalized_entropy

def test_entropy_uniform_is_one():
    assert normalized_entropy(torch.tensor([5.0, 5.0, 5.0, 5.0])) == pytest.approx(1.0)


def test_entropy_one_hot_is_zero():
    assert normalized_entropy(torch.tensor([0.0, 7.0, 0.0, 0.0])) == pytest.approx(0.0)


def test_entropy_zero_counts_is_zero():
    assert normalized_entropy(torch.zeros(4)) == 0.0


def test_entropy_single_expert_is_zero():
    # N=1: log2(1)=0, the normalizer is undefined -> defined as 0.0 (no spread to measure).
    assert normalized_entropy(torch.tensor([9.0])) == 0.0


def test_entropy_orders_concentration():
    uniform = normalized_entropy(torch.tensor([4.0, 4.0, 4.0, 4.0]))
    lopsided = normalized_entropy(torch.tensor([10.0, 1.0, 1.0, 0.0]))
    one_hot = normalized_entropy(torch.tensor([12.0, 0.0, 0.0, 0.0]))
    assert one_hot < lopsided < uniform
    assert isinstance(uniform, float)


# --------------------------------------------------------------------- max_win_share

def test_max_win_share_simple():
    assert max_win_share(torch.tensor([1.0, 3.0, 0.0, 0.0])) == 0.75


def test_max_win_share_zero_counts_is_zero():
    assert max_win_share(torch.zeros(4)) == 0.0


# ----------------------------------------------------------------- mean_pairwise_cosine

def test_cosine_identical_rows_is_one():
    stances = torch.ones(4, 6)
    assert mean_pairwise_cosine(stances) == pytest.approx(1.0, abs=1e-6)


def test_cosine_orthonormal_rows_is_zero():
    assert abs(mean_pairwise_cosine(torch.eye(4))) <= 1e-6


def test_cosine_zero_row_contributes_zero():
    # pairs: (0,1)=1 (identical rows), both pairs with the zero row = 0
    # -> mean over 3 pairs = 1/3.
    stances = torch.tensor([[1.0, 2.0], [1.0, 2.0], [0.0, 0.0]])
    assert mean_pairwise_cosine(stances) == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_cosine_single_row_is_zero():
    # N=1 has no off-diagonal pairs -> defined as 0.0.
    assert mean_pairwise_cosine(torch.tensor([[3.0, 4.0]])) == 0.0


# ---------------------------------------------------------------------- spectral_norm

def test_spectral_norm_permutation_is_one():
    assert spectral_norm(torch.tensor([[0.0, 1.0], [1.0, 0.0]])) == pytest.approx(1.0)


def test_spectral_norm_diagonal_is_max_abs():
    assert spectral_norm(torch.diag(torch.tensor([3.0, -1.0, 2.0]))) == pytest.approx(3.0)


# ------------------------------------------------------------------- per_layer_metrics

def _tiny_block(seed=3):
    torch.manual_seed(seed)
    trunk = SynthMLP(d=16, i=32)
    return SecondOrderUpcycledMoeBlock(
        trunk, num_experts=4, rank=4, hidden_size=16, intermediate_size=32,
        d_obs=8, d_attn=8, d_e=8, top_k=2,
    )


def test_per_layer_metrics_fresh_block_is_zeroed():
    m = per_layer_metrics(_tiny_block())
    assert set(m) == {"win_counts", "H", "max_share", "ema_win", "rel_mem_spec"}
    assert torch.equal(m["win_counts"], torch.zeros(4))
    assert (m["H"], m["max_share"], m["rel_mem_spec"]) == (0.0, 0.0, 0.0)
    assert isinstance(m["H"], float) and isinstance(m["rel_mem_spec"], float)


def test_per_layer_metrics_after_training_forward():
    block = _tiny_block()
    block.train()
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, 24, 16, generator=g) * 0.1
    block(x)

    m = per_layer_metrics(block)
    assert set(m) == {"win_counts", "H", "max_share", "ema_win", "rel_mem_spec"}
    # The greedy mask always picks k>=1 experts per token, so a train-mode
    # forward must leave nonzero cumulative win counts.
    assert torch.equal(m["win_counts"], block.diag_win_counts)
    assert m["win_counts"].sum() > 0
    assert torch.equal(m["ema_win"], block.ema_win)
    assert 0.0 < m["H"] <= 1.0
    assert 0.0 < m["max_share"] <= 1.0
    assert m["rel_mem_spec"] >= 0.0

    # Returned tensors are detached copies: mutating them never touches the block.
    m["win_counts"].add_(100.0)
    m["ema_win"].add_(100.0)
    assert block.diag_win_counts.sum() < 100.0
    assert block.ema_win.abs().max() < 100.0
