"""`SecondOrderUpcycledMoeBlock`: STE gradients, priors, autopoietic clock, dtypes."""

import pytest
import torch
from torch.utils import checkpoint

from conftest import SynthMLP
from ferd_moe import autopoietic
from ferd_moe import block as block_mod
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
