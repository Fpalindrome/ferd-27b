"""`SecondOrderUpcycledMoeBlock`: STE gradients, priors, autopoietic clock, dtypes."""

import pytest
import torch
from torch.utils import checkpoint

from conftest import SynthMLP
from ferd_moe import autopoietic
from ferd_moe import block as block_mod
from ferd_moe import decayed_cumsum, greedy_stance_repulsion
from ferd_moe.block import SecondOrderUpcycledMoeBlock

D, I, N, R, K = 128, 256, 4, 8, 2
SMALL = dict(d_obs=16, d_attn=16, d_e=16)


def make_block(seed=0, top_k=K):
    torch.manual_seed(seed)
    trunk = SynthMLP(d=D, i=I)
    block = SecondOrderUpcycledMoeBlock(
        trunk, num_experts=N, rank=R, hidden_size=D, intermediate_size=I,
        top_k=top_k, **SMALL,
    )
    return trunk, block


def make_x(seed=1, B=1, T=48):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, D, generator=g) * 0.1


def autopoietic_buffers(block):
    return (block.ema_win, block.rel_mem, block.diag_win_counts)


def test_dense_only_bitwise():
    trunk, block = make_block()
    block.eval()                               # no state drift between forwards
    x = make_x()
    with torch.no_grad():                      # give the experts something to say
        block.lora_A_down.normal_(0, 0.05)
        block.lora_B_down.normal_(0, 0.05)
    moe_out = block(x)
    block.set_dense_only(True)
    assert block.dense_only is True
    dense = trunk(x)
    assert torch.equal(block(x), dense)        # bitwise, not approximately
    assert not torch.equal(moe_out, dense)     # the bypass really removed experts
    block.set_dense_only(False)
    assert block.dense_only is False
    assert torch.equal(block(x), moe_out)


def test_shape_and_batch_composition_invariance():
    _, block = make_block()
    block.eval()
    x = make_x()
    x_pad = torch.zeros(2, x.shape[1], D)
    x_pad[0] = x[0]                          # second batch row is pure padding
    assert torch.allclose(block(x), block(x_pad)[0:1], atol=1e-6)


def test_ste_grads_reach_every_observer():
    # Expert 3 is forced to lose every hard pick (score -1e4 -> softmax mass is
    # exactly 0 in fp32), so any gradient on its observer row can only come from
    # the straight-through votes_soft term (spec §5.4).
    monkey_target = N - 1
    real_greedy = block_mod.greedy_stance_repulsion

    def never_picks_last(scores, stances_l2, k, lam_r=1.0):
        s = scores.clone()
        s[..., monkey_target] = -1e4
        return real_greedy(s, stances_l2, k, lam_r)

    block_mod.greedy_stance_repulsion = never_picks_last
    try:
        _, block = make_block(seed=3)
        block.train()
        out = block(make_x(seed=4))
        assert out.shape == (1, 48, D)
        out.sum().backward()
    finally:
        block_mod.greedy_stance_repulsion = real_greedy
    grad = block.observers.grad
    assert grad is not None and grad.shape == block.observers.shape
    assert grad[monkey_target].abs().sum() > 0
    for i in range(N):
        assert grad[i].abs().sum() > 0, f"observer row {i} got no gradient"

    # The upcycled path (what Task 5's artifact loader feeds): a freshly built
    # block has A = B = 0, so LoRA grads are structurally zero there; once each
    # expert slice is loaded, the STE path must train every expert's LoRA.
    _, block = make_block(seed=3)
    bands = {"gate_proj": ((R, D), (I, R)), "up_proj": ((R, D), (I, R)),
             "down_proj": ((R, I), (D, R))}
    g = torch.Generator().manual_seed(7)
    state = {f"experts.{i}.{p}.{ab}": torch.randn(shape, generator=g) * 0.02
             for i in range(N) for p, (a, b) in bands.items()
             for ab, shape in (("A", a), ("B", b))}
    state["struct_e"] = torch.randn(N, SMALL["d_e"], generator=g) * 0.02
    block.apply_init(state)
    # per-expert slices, not the stacked tensor: expert 1 must not read expert 2
    assert torch.equal(block.lora_A_gate[1], state["experts.1.gate_proj.A"])
    assert not torch.equal(block.lora_A_gate[1], block.lora_A_gate[2])
    assert torch.equal(block.struct_e, state["struct_e"])
    block.train()
    block(make_x(seed=4)).sum().backward()
    assert (block.last_mask > 0).all(), "an expert won nothing; test is vacuous"
    loras = [p for n, p in block.named_parameters() if n.startswith("lora_")]
    assert len(loras) == 6
    for p in loras:
        assert p.grad is not None and p.grad.abs().sum() > 0, f"{p.shape} LoRA got no gradient"


def test_eval_is_bitwise_deterministic_and_state_free():
    _, block = make_block(seed=5)
    block.eval()
    x = make_x(seed=6)
    before = [b.clone() for b in autopoietic_buffers(block)]
    run1 = block(x)
    assert torch.equal(run1, block(x))
    assert torch.equal(run1, block(x))
    assert float(block.last_mask.sum()) == pytest.approx(K, rel=1e-5)  # MoE ran
    for b0, b1 in zip(before, autopoietic_buffers(block)):
        assert torch.equal(b0, b1)


def test_reset_restores_bitwise_determinism():
    _, block = make_block(seed=7)
    x = make_x(seed=8)
    block.eval()
    run1 = block(x)
    block.train()
    for _ in range(3):
        block(x)
    assert any(bool(b.abs().sum()) for b in autopoietic_buffers(block))
    block.reset_autopoietic_state()
    for b in autopoietic_buffers(block):
        assert torch.equal(b, torch.zeros_like(b))
    block.eval()
    assert torch.equal(block(x), run1)


def test_bf16_in_bf16_out():
    trunk, block = make_block(seed=9)
    trunk.to(torch.bfloat16)
    block.to(torch.bfloat16)
    own = [p for n, p in block.named_parameters() if not n.startswith("trunk.")]
    assert own and all(p.dtype == torch.float32 for p in own)
    assert block.struct_e.dtype == torch.float32
    assert block.last_mask.dtype == torch.float32
    assert trunk.gate_proj.weight.dtype == torch.bfloat16
    block.eval()
    x = make_x(seed=10).to(torch.bfloat16)
    out = block(x)
    assert out.dtype == torch.bfloat16 and out.shape == x.shape
    assert torch.isfinite(out.float()).all()


def test_recompute_writes_state_once():
    _, block = make_block(seed=11)
    x = make_x(seed=12)
    block.train()
    ck = checkpoint.checkpoint(
        block, x, use_reentrant=False, context_fn=autopoietic.ckpt_context
    )
    ck.sum().backward()
    with_ckpt = block.diag_win_counts.clone()
    mask_ckpt = block.last_mask.clone()
    assert bool(with_ckpt.abs().sum()), "no expert ever won; test is vacuous"
    block.reset_autopoietic_state()
    block(x).sum().backward()
    assert torch.equal(with_ckpt, block.diag_win_counts)
    # replay must be bitwise reproducible, i.e. the prior may not drift inside
    # the checkpointed region (otherwise the recomputed graph is not the saved one)
    assert torch.equal(mask_ckpt, block.last_mask)


def test_zero_lora_delta_equals_dense():
    trunk, block = make_block(seed=13)
    block.train()
    x = make_x(seed=14)
    out = block(x)
    assert torch.allclose(out, trunk(x), atol=1e-4)
    assert float(block.last_mask.sum()) == pytest.approx(K, rel=1e-5)
    assert (block.last_mask > 0).any()


def test_nonzero_lora_composition_matches_pinned_formula():
    """Every expert delta interpolates against the PINNED dense output (§5.6), not
    the partially composed row — otherwise a token's k>1 experts chain together."""
    trunk, block = make_block(seed=15)
    g = torch.Generator().manual_seed(21)
    bands = {"gate_proj": ((R, D), (I, R)), "up_proj": ((R, D), (I, R)),
             "down_proj": ((R, I), (D, R))}
    state = {f"experts.{i}.{p}.{ab}": torch.randn(shape, generator=g) * 0.05
             for i in range(N) for p, (a, b) in bands.items()
             for ab, shape in (("A", a), ("B", b))}
    state["struct_e"] = torch.randn(N, SMALL["d_e"], generator=g) * 0.05
    block.apply_init(state)
    block.eval()                        # prior stays zero: eval never moves state
    x = make_x(seed=16)

    with torch.no_grad():
        out = block(x)
        # Independent reference (§5.2 + §5.3 with prior = 0, since ema_win/rel_mem
        # are still zero) and §5.6 deltas, recomputed here in plain code instead of
        # read back out of the block, so both sides are not the same code path.
        xs = x.float()
        s = torch.einsum("btd,ned->btne", xs, block.observers)
        sh = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        e = block.struct_e.view(1, 1, N, SMALL["d_e"]).expand(*x.shape[:2], N, SMALL["d_e"])
        keys = torch.cat([s, e], dim=-1) @ block.W_k
        L0 = (s @ block.W_q) @ keys.transpose(-1, -2) / SMALL["d_attn"] ** 0.5
        scores = L0.mean(dim=-1)
        mask1, _ = greedy_stance_repulsion(scores, sh, K, block.lam_r)
        fatigue = block.alpha_f * decayed_cumsum(mask1, block.gamma_tok)
        scores2 = scores - fatigue / (1 + fatigue.mean(dim=(1, 2), keepdim=True))
        mask, votes_hard = greedy_stance_repulsion(scores2, sh, K, block.lam_r)
        assert torch.allclose(block.last_mask, mask.mean(dim=(0, 1)), atol=1e-6), \
            "reference selection does not reproduce the block's mask; test proves nothing"
        assert int((mask.sum(-1) == K).sum()) > 0, "no token picked k experts"

        dense = trunk(x).float()
        expected = dense.clone()
        for i in range(N):
            sel = mask[..., i] > 0
            if not bool(sel.any()):
                continue
            xt, x32 = x[sel], x[sel].float()
            hg = (trunk.gate_proj(xt).float()
                  + (x32 @ block.lora_A_gate[i].T) @ block.lora_B_gate[i].T)
            hu = (trunk.up_proj(xt).float()
                  + (x32 @ block.lora_A_up[i].T) @ block.lora_B_up[i].T)
            h = trunk.act_fn(hg) * hu
            y_i = (trunk.down_proj(h.to(xt.dtype)).float()
                   + (h @ block.lora_A_down[i].T) @ block.lora_B_down[i].T)
            expected[sel] = expected[sel] + votes_hard[..., i][sel, None] * (y_i - dense[sel])

    ATOL = 1e-5
    assert torch.allclose(out.float(), expected, atol=ATOL)
    # the expert contributions must dwarf the tolerance, else allclose is vacuous
    assert (out.float() - dense).abs().max() > 20 * ATOL
# --------------------------------------------------------------------------- #
# §5.4 popularity prior. The prior reads the UNIT-MAX renormalized memory
# R̂ = R / max(R.max(), ε), never the raw EMA. The fixture below zeroes W_q, so
# the attention logits are exactly zero and the §5.4 prior is the *only* live
# selection signal — which makes the prior vector directly observable in the
# scores handed to greedy.
#
# Fixture math (hand-derivable):
#   R = [[0.50, 0.00, 0.00],          ê = [0.9, 0.1, 0.4]
#        [0.25, 0.50, 0.00],          κ_R = 0.3, α_e = 0.2
#        [0.00, 0.50, 0.50]]
#   R̂ = R / 0.5  ->  colmean(R̂) = [1/2, 2/3, 1/3]
#   spec prior = -0.3 * [1/2, 2/3, 1/3] - 0.2 * ê = [-0.33, -0.22, -0.18]
#   raw-prior bug: colmean(R) = [1/4, 1/3, 1/6]
#               -> [-0.255, -0.12, -0.13]   (different vector, violates §5.4)
# --------------------------------------------------------------------------- #

PRIOR_N = 3
PRIOR_R = torch.tensor(
    [
        [0.50, 0.00, 0.00],
        [0.25, 0.50, 0.00],
        [0.00, 0.50, 0.50],
    ]
)
PRIOR_EMA = torch.tensor([0.9, 0.1, 0.4])


def make_prior_block(seed=0, r_mem=PRIOR_R, kappa_R=0.3, alpha_e=0.2, lam_r=1.0):
    """Train-mode N=3 block with pre-seeded ê/R and zeroed attention logits."""
    torch.manual_seed(seed)
    trunk = SynthMLP(d=D, i=I)
    block = SecondOrderUpcycledMoeBlock(
        trunk, num_experts=PRIOR_N, rank=R, hidden_size=D, intermediate_size=I,
        top_k=K, kappa_R=kappa_R, alpha_e=alpha_e, lam_r=lam_r, **SMALL,
    )
    block.train()
    with torch.no_grad():
        block.W_q.zero_()                    # scores == 0 -> prior is all of it
        block.rel_mem.copy_(r_mem)
        block.ema_win.copy_(PRIOR_EMA)
    return block


def forward_capture(block, x):
    """Run ``block(x)`` with greedy spied; return (pass-1 scores, stances, mask)."""
    seen = {}
    real = block_mod.greedy_stance_repulsion

    def spy(scores, stances_l2, k, lam_r=1.0):
        if "scores" not in seen:                 # pass 1: scores + prior, no fatigue
            seen["scores"] = scores.detach().clone()
            seen["stances"] = stances_l2.detach().clone()
            seen["k"] = k
            seen["lam_r"] = lam_r
        return real(scores, stances_l2, k, lam_r)

    block_mod.greedy_stance_repulsion = spy
    try:
        mask = block(x)
    finally:
        block_mod.greedy_stance_repulsion = real
    return seen["scores"], seen["stances"], mask, seen["k"], seen["lam_r"]


def prior_fixture_prior(block, scale=1.0):
    """The prior a *raw* colmean would produce (the §5.4 bug), at R scale."""
    return -block.kappa_R * (PRIOR_R * scale).mean(0) - block.alpha_e * PRIOR_EMA


def test_prior_reads_unit_max_renormalized_memory():
    """§5.4: the prior is built from R̂ = R / max(R.max, ε), not the raw EMA."""
    x = make_x(seed=11, T=8)
    block = make_prior_block()
    scores, _, _, _, _ = forward_capture(block, x)

    rel_hat = PRIOR_R / PRIOR_R.max()
    expected = -block.kappa_R * rel_hat.mean(0) - block.alpha_e * PRIOR_EMA
    # logits are zeroed, so every pass-1 score row *is* the prior vector
    assert torch.equal(scores, expected.view(1, 1, PRIOR_N).expand_as(scores))
    # the fixture must actually exercise the prior: nonzero and non-uniform
    assert expected.abs().max().item() > 1e-3
    assert (expected.max() - expected.min()).item() > 1e-3
    # ... and the raw-colmean bug would have produced a materially different one
    assert not torch.allclose(scores[0, 0], prior_fixture_prior(block), atol=1e-3)


def test_prior_is_invariant_to_rel_mem_scale():
    """§5.4: doubling R leaves the prior bit-identical — it reads R̂, not R.

    A raw colmean would double the prior's spread instead, silently strengthening
    selection pressure as the λ_R EMA accumulates attention mass over a run.
    """
    x = make_x(seed=11, T=8)
    base = make_prior_block()
    doubled = make_prior_block(r_mem=PRIOR_R * 2.0)

    scores_a, _, mask_a, _, _ = forward_capture(base, x)
    scores_b, _, mask_b, _, _ = forward_capture(doubled, x)
    assert torch.equal(scores_a, scores_b)       # prior depends on shape, not scale
    assert torch.equal(mask_a, mask_b)           # so selection is unchanged too
