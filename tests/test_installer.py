"""Installer: target discovery, in-place wrapping, freeze manifest, injected switches."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from conftest import SynthDecoderLayer, SynthMLP, SynthQwen

from ferd_moe import (
    SecondOrderUpcycledMoeBlock,
    find_decoder_layers,
    full_attention_layer_indices,
    install_second_order_qwen,
    set_dense_only,
)

D, I = 128, 256
N, R, K = 4, 8, 2
SMALL = dict(num_experts=N, rank=R, top_k=K, d_obs=16, d_attn=16, d_e=16)
# Independent restatement of the §7 freeze list: observers + the six LoRA factors.
# `struct_e` is a buffer, `W_q`/`W_k` are fixed random features (deviation 6).
TRAINABLE_NAMES = ["observers"] + [
    f"lora_{ab}_{proj}" for ab in ("A", "B") for proj in ("gate", "up", "down")
]


def installed_blocks(model):
    return [m for m in model.modules() if isinstance(m, SecondOrderUpcycledMoeBlock)]


def test_full_attention_indices_from_layer_types():
    assert full_attention_layer_indices(SynthQwen().config) == [3, 7]


def test_full_attention_indices_fallback_interval():
    cfg = SimpleNamespace(layer_types=None, full_attention_interval=4, num_hidden_layers=33)
    assert full_attention_layer_indices(cfg) == list(range(3, 32, 4))


def test_find_decoder_layers_prefers_model_layers_then_largest_mlp_list():
    model = SynthQwen()
    assert find_decoder_layers(model) is model.model.layers

    class AltQwen(nn.Module):
        """No ``model.layers``: discovery must pick the largest `.mlp` ModuleList."""

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                num_hidden_layers=2, hidden_size=D, intermediate_size=I,
                layer_types=["linear_attention", "full_attention"],
            )
            self.blocks = nn.ModuleList([SynthDecoderLayer(d=D, i=I) for _ in range(5)])
            self.shared = nn.ModuleList([SynthDecoderLayer(d=D, i=I) for _ in range(2)])
            self.probes = nn.ModuleList([nn.Linear(4, 4) for _ in range(9)])

    alt = AltQwen()
    assert find_decoder_layers(alt) is alt.blocks          # 5 > 2; `.probes` has no `.mlp`
    manifest = install_second_order_qwen(alt, **SMALL)     # discovery feeds the installer
    assert manifest["target_layers"] == [1]
    assert isinstance(alt.blocks[1].mlp, SecondOrderUpcycledMoeBlock)


def test_installer_wraps_only_targets():
    model = SynthQwen()
    originals = [layer.mlp for layer in model.model.layers]
    manifest = install_second_order_qwen(model, **SMALL)

    assert manifest["target_layers"] == [3, 7]
    assert isinstance(model.model.layers[3].mlp, SecondOrderUpcycledMoeBlock)
    assert isinstance(model.model.layers[7].mlp, SecondOrderUpcycledMoeBlock)
    assert model.model.layers[3].mlp.trunk is originals[3]   # frozen trunk, moved not copied
    for index, original in enumerate(originals):
        if index not in (3, 7):
            assert model.model.layers[index].mlp is original
            assert isinstance(model.model.layers[index].mlp, SynthMLP)

    with pytest.raises(RuntimeError):                        # plan deviation 5: hard guard
        install_second_order_qwen(model, **SMALL)


def test_trainable_set_and_manifest_are_exact():
    model = SynthQwen()
    manifest = install_second_order_qwen(model, **SMALL)
    blocks = installed_blocks(model)
    assert len(blocks) == 2

    block = blocks[0]
    for name in TRAINABLE_NAMES:
        assert getattr(block, name).requires_grad is True
    trainable = {name for name, p in block.named_parameters() if p.requires_grad}
    assert trainable == set(TRAINABLE_NAMES)

    per_block = sum(getattr(block, name).numel() for name in TRAINABLE_NAMES)
    assert manifest["trainable_params"] == 2 * per_block
    assert isinstance(manifest["trainable_MB"], float)
    assert manifest["trainable_MB"] == pytest.approx(2 * per_block * 4 / 1e6, rel=0, abs=1e-12)

    # Frozen set: fixed random features plus the whole trunk, counted in the total.
    assert block.W_q.requires_grad is False and block.W_k.requires_grad is False
    assert all(p.requires_grad is False for p in block.trunk.parameters())
    frozen_per_block = block.W_q.numel() + block.W_k.numel() + sum(
        p.numel() for p in block.trunk.parameters()
    )
    frozen = sum(p.numel() for b in blocks for _, p in b.named_parameters() if not p.requires_grad)
    assert frozen == 2 * frozen_per_block
    assert manifest["trainable_params"] + frozen == sum(
        p.numel() for b in blocks for _, p in b.named_parameters()
    )

    # The freeze pass is scoped to installed blocks: untouched layers stay trainable.
    assert all(p.requires_grad for p in model.model.layers[0].mlp.parameters())


def test_block_kwargs_pass_through_and_are_recorded():
    model = SynthQwen()
    manifest = install_second_order_qwen(model, **SMALL)
    assert manifest["block_kwargs"]["num_experts"] == N
    assert manifest["block_kwargs"]["rank"] == R
    assert manifest["block_kwargs"]["d_obs"] == 16
    assert manifest["block_kwargs"]["hidden_size"] == model.config.hidden_size
    assert manifest["block_kwargs"]["intermediate_size"] == model.config.intermediate_size
    for block in installed_blocks(model):
        assert (block.num_experts, block.rank, block.top_k) == (N, R, K)
        assert (block.d_obs, block.d_attn, block.d_e) == (16, 16, 16)
        assert block.hidden_size == D and block.intermediate_size == I


def test_init_state_is_keyed_by_layer_index():
    model = SynthQwen()
    block_ref = SecondOrderUpcycledMoeBlock(
        SynthMLP(d=D, i=I), hidden_size=D, intermediate_size=I, **SMALL
    )
    keys = [f"experts.{i}.{proj}.{ab}" for i in range(N)
            for proj in ("gate_proj", "up_proj", "down_proj") for ab in ("A", "B")]
    state = {k: torch.randn_like(block_ref._init_targets()[k]) for k in keys}
    state["struct_e"] = torch.randn(N, 16)

    install_second_order_qwen(model, target_layers=[7], init_state={7: state}, **SMALL)
    wrapped = model.model.layers[7].mlp
    torch.testing.assert_close(wrapped.lora_A_gate[2], state["experts.2.gate_proj.A"], atol=0, rtol=0)
    torch.testing.assert_close(wrapped.lora_B_down[1], state["experts.1.down_proj.B"], atol=0, rtol=0)
    torch.testing.assert_close(wrapped.struct_e, state["struct_e"], atol=0, rtol=0)
    assert isinstance(model.model.layers[3].mlp, SynthMLP)   # only layer 7 targeted


def test_reset_injection_zeroes_every_installed_block():
    model = SynthQwen()
    install_second_order_qwen(model, **SMALL)
    blocks = installed_blocks(model)
    assert hasattr(model, "set_autopoietic_reset")
    for block in blocks:
        with torch.no_grad():
            for buffer in (block.ema_win, block.rel_mem, block.diag_win_counts,
                           block.ema_win_prev, block.rel_mem_prev):
                buffer.fill_(1.0)

    model.set_autopoietic_reset()

    for block in blocks:
        assert torch.count_nonzero(block.ema_win) == 0
        assert torch.count_nonzero(block.rel_mem) == 0
        assert torch.count_nonzero(block.diag_win_counts) == 0
        assert torch.count_nonzero(block.ema_win_prev) == 0
        assert torch.count_nonzero(block.rel_mem_prev) == 0


def test_dense_only_switch_reaches_every_block():
    model = SynthQwen()
    install_second_order_qwen(model, **SMALL)
    blocks = installed_blocks(model)
    assert hasattr(model, "set_dense_only")

    model.set_dense_only(True)
    assert all(b.dense_only for b in blocks)
    set_dense_only(model, False)                               # module-level form (R7)
    assert all(not b.dense_only for b in blocks)
    set_dense_only(model, True)
    assert all(b.dense_only for b in blocks)
    set_dense_only(SynthQwen(), True)                          # zero blocks: no-op, no raise


def test_injected_switches_follow_their_own_model():
    model = SynthQwen()
    install_second_order_qwen(model, **SMALL)
    clone = copy.deepcopy(model)

    clone.set_dense_only(True)
    with torch.no_grad():
        for block in installed_blocks(clone):
            block.ema_win.fill_(1.0)
    clone.set_autopoietic_reset()

    assert installed_blocks(clone) and all(b.dense_only for b in installed_blocks(clone))
    assert all(torch.count_nonzero(b.ema_win) == 0 for b in installed_blocks(clone))
    assert not any(b.dense_only for b in installed_blocks(model))   # the original is untouched
