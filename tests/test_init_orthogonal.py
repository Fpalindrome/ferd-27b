"""SVD spectral-band LoRA init: band algebra, struct embeddings, artifact I/O, fetch.

Nothing here touches the network or the Hugging Face hub: the hub fetch path is
exercised with monkeypatched private helpers, the local path with a fake
safetensors snapshot directory built in ``tmp_path``.
"""

import json
import re
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

from conftest import SynthMLP
from ferd_moe import (
    SecondOrderUpcycledMoeBlock,
    build_layer_init,
    fetch_layer_weights,
    fetch_layer_weights_stream,
    load_init,
    orthogonality_report,
    save_init,
)
from ferd_moe import svd_init

D, I, N, R, Q = 64, 96, 4, 8, 32
LAY = 7
PROJ = ("gate_proj", "up_proj", "down_proj")
SEED_BASE = 1_000_003
IN_DIM = {"gate_proj": D, "up_proj": D, "down_proj": I}
OUT_DIM = {"gate_proj": I, "up_proj": I, "down_proj": D}


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"gate_proj": torch.randn(96, 64, generator=g),
            "up_proj": torch.randn(96, 64, generator=g),
            "down_proj": torch.randn(64, 96, generator=g)}


def _state(weights=None, *, layer=LAY, num_experts=N, rank=R, q=None, **kw):
    return build_layer_init(
        _weights() if weights is None else weights,
        num_experts=num_experts,
        rank=rank,
        layer=layer,
        q=q,
        **kw,
    )


def _bands(state, proj):
    return [state[f"experts.{i}.{proj}.A"] for i in range(N)]


def _max_dev(bands, rank):
    """max_i ‖A_i A_iᵀ − I‖_maxabs and max_{i≠j} ‖A_i A_jᵀ‖_maxabs."""
    eye = torch.eye(rank)
    dev = 0.0
    for i, Ai in enumerate(bands):
        dev = max(dev, (Ai @ Ai.T - eye).abs().max().item())
        for j, Aj in enumerate(bands):
            if i != j:
                dev = max(dev, (Ai @ Aj.T).abs().max().item())
    return dev


def _make_block(seed=0):
    torch.manual_seed(seed)
    return SecondOrderUpcycledMoeBlock(
        SynthMLP(d=D, i=I), num_experts=N, rank=R, hidden_size=D, intermediate_size=I, d_e=64
    )


# -- band algebra -------------------------------------------------------------


def test_band_rows_orthonormal():
    state = _state()
    assert set(state) == {f"experts.{i}.{p}.{ab}" for i in range(N) for p in PROJ for ab in "AB"} | {
        "struct_e"
    }
    eye = torch.eye(R)
    for proj in PROJ:
        for i in range(N):
            A = state[f"experts.{i}.{proj}.A"]
            B = state[f"experts.{i}.{proj}.B"]
            assert A.shape == (R, IN_DIM[proj]), proj
            assert B.shape == (OUT_DIM[proj], R), proj
            assert A.dtype == B.dtype == torch.float32
            # Nonzero-ness is the whole point of the artifact: a zero row on either
            # side makes the delta x @ Aᵀ @ Bᵀ identically zero (dead expert, R6c).
            assert A.abs().max() > 0
            assert torch.allclose(A @ A.T, eye, atol=1e-5), f"{proj} band {i}"


def test_cross_band_disjoint():
    state = _state(q=Q)
    for proj in PROJ:
        bands = _bands(state, proj)
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                dev = (bands[i] @ bands[j].T).abs().max().item()
                assert dev < 1e-5, f"{proj} bands {i},{j} overlap: {dev}"


def test_delta_reconstructs_q_band_projection():
    """Σ_i B_i A_i / s_init == the rank-q band projection — an exact tiling of
    ``[0, q)`` by the N bands: a dropped, short or duplicated band shows up here."""
    weights = _weights()
    scale = 0.1
    state = _state(weights, init_scale=scale, q=Q)
    seed = svd_init.svd_seed(SEED_BASE, LAY)
    for proj in PROJ:
        W = weights[proj]
        U, S, V = svd_init.seeded_svd_lowrank(W.float(), Q, seed)
        expected = (U * S) @ V.T
        got = sum(state[f"experts.{i}.{proj}.B"] @ state[f"experts.{i}.{proj}.A"] for i in range(N))
        atol = 1e-3 * W.norm().item()
        assert got.shape == W.shape
        assert torch.allclose(got / scale, expected, atol=atol), (
            f"{proj}: {(got / scale - expected).abs().max().item():.3e} vs atol {atol:.3e}"
        )


def test_q_defaults_to_num_experts_times_rank():
    weights = _weights()
    default, explicit = _state(weights), _state(weights, q=N * R)
    assert set(default) == set(explicit)
    assert all(torch.equal(default[k], explicit[k]) for k in default)


def test_q_is_threaded_into_the_svd(monkeypatch):
    """A wider ``q`` really reaches the SVD: band 0 is the leading slice of the
    q-band basis, and the N bands still tile it orthonormally."""
    seen = []
    real = svd_init.seeded_svd_lowrank

    def spy(W, q, seed):
        seen.append(q)
        return real(W, q, seed)

    monkeypatch.setattr(svd_init, "seeded_svd_lowrank", spy)
    weights = _weights()
    _state(weights)
    assert seen == [N * R] * 3, "q must default to num_experts*rank for every projection"

    seen.clear()
    wide = _state(weights, q=Q + 16)
    assert seen == [Q + 16] * 3
    assert orthogonality_report(wide, R)["max_abs_dev"] < 1e-5
    seed = svd_init.svd_seed(SEED_BASE, LAY)
    for proj in PROJ:
        _, _, V = real(weights[proj], Q + 16, seed)
        assert torch.equal(wide[f"experts.0.{proj}.A"], V[:, :R].T)


def test_init_scale_baked_into_B_only():
    weights = _weights()
    s1, s2 = _state(weights, init_scale=0.1), _state(weights, init_scale=0.2)
    for proj in PROJ:
        for i in range(N):
            b1, b2 = s1[f"experts.{i}.{proj}.B"], s2[f"experts.{i}.{proj}.B"]
            assert b1.abs().max() > 0
            assert b2.abs().max() == pytest.approx(2 * b1.abs().max().item(), rel=1e-6)
            assert torch.allclose(b2, 2 * b1, rtol=1e-6, atol=0.0)
            # A carries the orthonormal directions only: scale-free, bitwise.
            assert torch.equal(s1[f"experts.{i}.{proj}.A"], s2[f"experts.{i}.{proj}.A"])
    assert torch.equal(s1["struct_e"], s2["struct_e"])


def test_struct_e_normalized_with_seeded_reprojection():
    weights = _weights()
    e = _state(weights, layer=11)["struct_e"]
    assert e.shape == (N, 64)
    assert torch.allclose(e.norm(dim=-1), torch.ones(N), atol=1e-6)
    assert torch.equal(e, _state(weights, layer=11)["struct_e"]), "same layer+seeds must repeat"
    assert not torch.equal(e, _state(weights, layer=12)["struct_e"]), "layer must change the draw"
    assert torch.allclose(e, _struct_e_reference(weights, layer=11), atol=1e-6)


def _struct_e_reference(weights, *, layer, d_e=64, seed_base=SEED_BASE):
    """spec §6 struct-embedding formula, re-derived from the pinned seeds."""
    seed = svd_init.svd_seed(seed_base, layer)
    e = torch.zeros(N, d_e)
    for p_idx, proj in enumerate(PROJ):
        W = weights[proj].float()
        U, S, V = svd_init.seeded_svd_lowrank(W, N * R, seed)
        aligned = V if proj == "down_proj" else U            # intermediate-sized side
        G = torch.randn(
            aligned.shape[0],
            d_e,
            generator=torch.Generator().manual_seed(seed_base + layer * 3 + p_idx),
        )
        for i in range(N):
            band = slice(i * R, (i + 1) * R)
            for k in range(R):
                e[i] += S[band][k].sqrt() * (G.T @ aligned[:, band][:, k])
    return e / e.norm(dim=-1, keepdim=True)


# -- input validation / dtypes ------------------------------------------------


def test_build_layer_init_upcasts_non_fp32_weights():
    low = {p: w.to(torch.bfloat16) for p, w in _weights().items()}
    state = _state(low)
    assert all(t.dtype == torch.float32 for t in state.values())
    assert torch.allclose(state["struct_e"], _state()["struct_e"], atol=2e-2)


def test_build_layer_init_rejects_bad_inputs():
    weights = _weights()
    with pytest.raises(ValueError, match="gate_proj"):
        _state({k: v for k, v in weights.items() if k != "gate_proj"})
    with pytest.raises(ValueError, match="q"):
        _state(weights, num_experts=8, rank=16)                    # q default 128 > min dim
    with pytest.raises(ValueError, match="q"):
        _state(weights, q=N * R - 1)                               # bands would not tile
    for bad in (0.0, -0.1):                                        # zero scale = dead experts
        with pytest.raises(ValueError, match="init_scale"):
            _state(weights, init_scale=bad)


# -- artifact I/O -------------------------------------------------------------


def test_build_layer_init_leaves_the_global_rng_untouched():
    """Seeding ``svd_lowrank`` must not steal the caller's random stream."""
    torch.manual_seed(99)
    before = torch.randn(4)
    torch.manual_seed(99)
    _state()
    assert torch.equal(torch.randn(4), before)


def test_save_load_roundtrip_and_apply_init(tmp_path):
    state = _state()
    stem = tmp_path / "init"
    path = save_init(stem, {LAY: state}, {"rank": R})
    assert path == stem.with_suffix(".safetensors") and path.exists()
    assert stem.with_suffix(".json").exists()

    per_layer, manifest = load_init(path)
    assert manifest == {"rank": R}
    assert set(per_layer) == {LAY}
    assert set(per_layer[LAY]) == set(state)
    assert all(torch.equal(per_layer[LAY][k], state[k]) for k in state)

    with safe_open(path, framework="pt") as f:
        assert set(f.keys()) == {f"L{LAY}.{k}" for k in state}

    block = _make_block()
    assert svd_init._PROJ_TO_LORA == SecondOrderUpcycledMoeBlock._PROJ_TO_LORA
    block.apply_init(state)
    for proj, tail in svd_init._PROJ_TO_LORA.items():
        for i in range(N):
            A = getattr(block, f"lora_A_{tail}")[i]
            B = getattr(block, f"lora_B_{tail}")[i]
            assert torch.equal(A, state[f"experts.{i}.{proj}.A"])
            assert torch.equal(B, state[f"experts.{i}.{proj}.B"])
            assert B.abs().max() > 0                               # no dead experts
    assert torch.equal(block.struct_e, state["struct_e"])


def test_save_init_stores_flat_fp32_contiguous_keys(tmp_path):
    state = _state()
    state["struct_e"] = torch.randn(64, N).T                       # strided fp32 view
    state["experts.0.up_proj.B"] = state["experts.0.up_proj.B"].to(torch.bfloat16)
    path = save_init(tmp_path / "init", {3: state, 11: _state(layer=11)}, {"n": N})

    per_layer, _ = load_init(path)
    assert set(per_layer) == {3, 11}
    for key in state:
        t = per_layer[3][key]
        assert t.dtype == torch.float32 and t.is_contiguous()
        assert torch.equal(t, state[key].to(torch.float32))
    assert torch.equal(per_layer[11]["struct_e"], _state(layer=11)["struct_e"])
    assert json.loads(Path(str(path)[:-len(".safetensors")] + ".json").read_text()) == {"n": N}


def test_load_init_requires_its_manifest_sibling(tmp_path):
    save_init(tmp_path / "a", {2: _state(layer=2)}, {"rank": R})
    tmp_path.joinpath("a.json").unlink()
    with pytest.raises(FileNotFoundError, match="a.json"):
        load_init(tmp_path / "a.safetensors")


def test_load_init_rejects_keys_without_a_layer_prefix(tmp_path):
    st_save_file({"experts.0.gate_proj.A": torch.zeros(R, D)}, tmp_path / "raw.safetensors")
    (tmp_path / "raw.json").write_text("{}")
    with pytest.raises(ValueError, match="L\\{layer\\}|layer prefix|experts.0"):
        load_init(tmp_path / "raw.safetensors")


# -- orthogonality report -----------------------------------------------------


def test_orthogonality_report_matches_direct_statistic():
    state = _state()
    rep = orthogonality_report(state, R)
    assert set(rep) == {"max_abs_dev", *PROJ}
    assert all(isinstance(v, float) for v in rep.values())
    for proj in PROJ:
        assert rep[proj] == pytest.approx(_max_dev(_bands(state, proj), R), rel=1e-5, abs=1e-12)
        assert rep[proj] < 1e-5
    assert rep["max_abs_dev"] == pytest.approx(max(rep[p] for p in PROJ), rel=1e-6, abs=1e-12)


def test_orthogonality_report_flags_a_violation():
    state = _state()
    g = torch.Generator().manual_seed(4)
    state["experts.2.up_proj.A"] = torch.randn(R, D, generator=g)   # rows not orthonormal
    rep = orthogonality_report(state, R)
    assert rep["up_proj"] > 1.0 and rep["max_abs_dev"] >= rep["up_proj"]
    assert rep["gate_proj"] < 1e-5 and rep["down_proj"] < 1e-5


def test_orthogonality_report_sees_cross_band_overlap():
    """Duplicating a band leaves every ``A_i A_iᵀ`` exactly ``I``, so only an
    ``i≠j`` check can flag it — the overlap Task 6's gate exists to catch."""
    state = _state()
    for ab in "AB":
        state[f"experts.3.gate_proj.{ab}"] = state[f"experts.0.gate_proj.{ab}"].clone()
    rep = orthogonality_report(state, R)
    assert rep["gate_proj"] == pytest.approx(1.0, abs=1e-4), "A_3 A_0ᵀ == I must register"
    assert rep["max_abs_dev"] == rep["gate_proj"]
    assert rep["up_proj"] < 1e-5 and rep["down_proj"] < 1e-5


def test_orthogonality_report_rejects_a_wrong_rank():
    with pytest.raises(ValueError, match="rank"):
        orthogonality_report(_state(), R + 1)


# -- layer-weight fetch (local mmap + hub streaming) --------------------------


def _fake_snapshot(
    directory: Path, weights: dict[str, torch.Tensor], *, layer=LAY, prefix="model.language_model"
):
    """Write a Qwen-shaped safetensors snapshot: optional index + shard file(s)."""
    directory.mkdir(parents=True, exist_ok=True)
    key_of = {p: f"{prefix}.layers.{layer}.mlp.{p}.weight" for p in PROJ}
    shards = {"model-00001-of-00002.safetensors": [p for p in PROJ if p != "down_proj"],
              "model-00002-of-00002.safetensors": ["down_proj"]}
    weight_map = {}
    for shard, projs in shards.items():
        st_save_file({key_of[p]: weights[p] for p in projs}, directory / shard)
        weight_map |= {key_of[p]: shard for p in projs}
    weight_map["lm_head.weight"] = "model-00002-of-00002.safetensors"      # unrelated key
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": weight_map})
    )
    return directory


def test_fetch_layer_weights_from_local_dir(tmp_path):
    weights = _weights()
    _fake_snapshot(tmp_path / "snap", weights)
    got = fetch_layer_weights(str(tmp_path / "snap"), LAY)
    assert set(got) == set(PROJ)
    assert all(torch.equal(got[p], weights[p]) for p in PROJ)


def test_fetch_layer_weights_local_dir_handles_other_prefix_and_single_file(tmp_path):
    weights = _weights()
    _fake_snapshot(tmp_path / "alt", weights, prefix="model")
    assert torch.equal(
        fetch_layer_weights(str(tmp_path / "alt"), LAY)["gate_proj"], weights["gate_proj"]
    )

    single = tmp_path / "single"
    single.mkdir()
    prefix = "model.language_model"
    st_save_file(
        {f"{prefix}.layers.{LAY}.mlp.{p}.weight": weights[p] for p in PROJ},
        single / "model.safetensors",
    )
    got = fetch_layer_weights(str(single), LAY)
    assert all(torch.equal(got[p], weights[p]) for p in PROJ)


def test_fetch_layer_weights_reports_missing_tensors(tmp_path):
    _fake_snapshot(tmp_path / "snap", _weights())
    with pytest.raises(KeyError, match=str(LAY + 1)):                # layer not present
        fetch_layer_weights(str(tmp_path / "snap"), LAY + 1)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="empty"):
        fetch_layer_weights(str(empty), LAY)


def test_fetch_layer_weights_rejects_a_missing_local_path():
    missing = "C:/definitely/not/a/snapshot/dir"
    with pytest.raises(FileNotFoundError, match=re.escape(missing)):
        fetch_layer_weights(missing, LAY)


def test_fetch_layer_weights_hub_path_uses_locate_and_stream(monkeypatch):
    weights = _weights()
    shard_of = {"gate_proj": "model-00001-of-00003.safetensors",
                "up_proj": "model-00001-of-00003.safetensors",
                "down_proj": "model-00002-of-00003.safetensors"}
    located, streamed = [], []

    def fake_locate(repo, key):
        located.append((repo, key))
        proj = key.split(".mlp.")[1].split(".")[0]
        return shard_of[proj]

    def fake_stream(repo, filename, key):
        streamed.append((repo, filename, key))
        return weights[key.split(".mlp.")[1].split(".")[0]]

    monkeypatch.setattr(svd_init, "_locate_shard", fake_locate)
    monkeypatch.setattr(svd_init, "_stream_tensor_from_hub", fake_stream)

    got = fetch_layer_weights("Qwen/Some-7B", LAY)
    assert set(got) == set(PROJ)
    assert all(torch.equal(got[p], weights[p]) for p in PROJ)
    assert [r for r, _ in located] == ["Qwen/Some-7B"] * 3
    assert [k.split(".mlp.")[1] for _, k in located] == [f"{p}.weight" for p in PROJ]
    assert {(r, f, k.split(".mlp.")[1].split(".")[0]) for r, f, k in streamed} == {
        ("Qwen/Some-7B", shard_of[p], p) for p in PROJ
    }

    # Stream-only variant: same helpers, no local-directory probe at all.
    streamed.clear()
    got2 = fetch_layer_weights_stream("Qwen/Some-7B", LAY)
    assert all(torch.equal(got2[p], weights[p]) for p in PROJ)
    assert len(streamed) == 3


def test_fetch_layer_weights_stream_propagates_a_missing_hub_key(monkeypatch):
    def fake_locate(repo, key):
        return "model-00001-of-00001.safetensors"

    def fake_stream(repo, filename, key):
        raise KeyError(f"{key} not in {filename}")

    monkeypatch.setattr(svd_init, "_locate_shard", fake_locate)
    monkeypatch.setattr(svd_init, "_stream_tensor_from_hub", fake_stream)
    with pytest.raises(KeyError, match=f"layers\\.{LAY}"):
        fetch_layer_weights_stream("Qwen/Some-7B", LAY)
