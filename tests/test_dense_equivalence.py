"""Spec T1 row 4: an installed model still reproduces its dense forward exactly.

Zero-initialised LoRA experts must be invisible (bitwise with ``dense_only``,
within tolerance on the live-but-delta-zero path), and non-zero experts must be
visible — otherwise the MoE path is dead and training it proves nothing.

The toy MLP stack is a contractive quadratic map, so eight ``SynthMLP`` layers in
series underflow to exact zero and every comparison below would be vacuous.  The
mini model is therefore two layers, the last one full-attention: the expert
delta lands on a non-degenerate signal and is not re-crushed downstream.
"""

import torch
from conftest import SynthQwen

from ferd_moe import SecondOrderUpcycledMoeBlock, install_second_order_qwen

D, I = 128, 256
N, R, K = 4, 8, 2
SMALL = dict(num_experts=N, rank=R, top_k=K, d_obs=16, d_attn=16, d_e=16)
# Input scale that keeps the two-layer output around O(1); see module docstring.
X_SCALE = 3.0
LAYER_TYPES = ["linear_attention", "full_attention"]   # → target layer [1]


def make_model_and_x(seed=0):
    torch.manual_seed(seed)
    model = SynthQwen(num_hidden_layers=len(LAYER_TYPES), layer_types=LAYER_TYPES)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(1, 16, D, generator=g) * X_SCALE
    return model.eval(), x


def forward(model, x):
    with torch.no_grad():                       # eval + no_grad: buffers stay zero, deterministic
        return model(x)


def installed_blocks(model):
    return [m for m in model.modules() if isinstance(m, SecondOrderUpcycledMoeBlock)]


def test_dense_only_is_bitwise_the_pre_install_forward():
    model, x = make_model_and_x()
    y0 = forward(model, x)
    assert y0.abs().max() > 1e-3                # a collapsed fixture proves nothing

    install_second_order_qwen(model, **SMALL)
    assert installed_blocks(model)              # the block is on the forward path
    model.set_dense_only(True)
    y1 = forward(model, x)

    assert torch.equal(y1, y0)                  # bitwise, not approximately
    assert all(b.dense_only for b in installed_blocks(model))


def test_zero_expert_delta_stays_dense_on_the_live_path():
    model, x = make_model_and_x()
    y0 = forward(model, x)

    install_second_order_qwen(model, **SMALL)
    model.set_dense_only(False)
    y2 = forward(model, x)

    assert torch.allclose(y2, y0, atol=1e-4)
    # The MoE path really ran (experts were selected), it was not another bypass.
    assert all(torch.count_nonzero(b.last_mask) > 0 for b in installed_blocks(model))


def test_nonzero_expert_state_changes_output():
    model, x = make_model_and_x()
    y0 = forward(model, x)

    install_second_order_qwen(model, **SMALL)
    model.set_dense_only(False)
    # delta = (x @ A.T) @ B.T, so a live path needs a non-zero A *and* B: A is the
    # already-initialised precondition, B is the random expert state under test.
    with torch.no_grad():
        for block in installed_blocks(model):
            block.lora_A_gate.normal_(0, 0.05)
            block.lora_B_gate.normal_(0, 0.05)

    y3 = forward(model, x)
    assert not torch.allclose(y3, y0, atol=1e-3)
    # An order of magnitude clear of the tolerance, so this cannot pass by luck.
    assert (y3 - y0).abs().max() > 1e-2

    model.set_dense_only(True)                  # the experts are off again
    assert torch.equal(forward(model, x), y0)
