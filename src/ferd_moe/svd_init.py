"""Offline SVD spectral-band LoRA init, struct embeddings, artifact I/O (spec §6).

One call per target layer: read that layer's three MLP projections (local mmap or
Hub Range-GET streaming), split the low-rank spectrum into ``num_experts``
contiguous bands, and emit the ``experts.{i}.{proj}.{A,B}`` + ``struct_e`` state
that :meth:`ferd_moe.block.SecondOrderUpcycledMoeBlock.apply_init` consumes.

Deviation 3 (spec §6 vs §10 test 1) — the band is split so that ``A`` alone holds
the orthonormal directions and ``B`` alone holds the magnitude::

    A_i = V[:, band].T            # [r, in]   rows exactly orthonormal
    B_i = U[:, band] * S[band]    # [out, r]  band projection, then *= init_scale

so ``B_i @ A_i == U_band diag(S_band) V_bandᵀ`` is still the *exact* rank-band
projection while ``s_init`` is baked into ``B`` only (the forward never
multiplies by ``s_init`` — no double scaling, §5.6).

Both sides must be nonzero: the expert delta is ``x @ Aᵀ @ Bᵀ``, so a zero row on
either side leaves the expert dead for the whole run (R6c).
"""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

DEFAULT_REPO = "Qwen/Qwen3.8-27B"
DEFAULT_SEED_BASE = 1_000_003

# Same content as ``SecondOrderUpcycledMoeBlock._PROJ_TO_LORA``.  Kept local so
# this offline module never imports the block; ``tests/test_init_orthogonal.py``
# asserts the two dictionaries agree, which is what makes the duplication safe.
_PROJ_TO_LORA = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
_PROJ_ORDER = ("gate_proj", "up_proj", "down_proj")
_A_KEY = re.compile(r"^experts\.(\d+)\.([^.]+)\.A$")
_LAYER_KEY = re.compile(r"^L(\d+)\.(.+)$")


# -- deterministic randomized SVD ---------------------------------------------


def svd_seed(seed_base: int, layer: int) -> int:
    """The seed ``build_layer_init`` uses for ``layer``'s ``svd_lowrank`` call.

    Pinned in one place so a run is reproducible from ``seed_base`` alone
    (spec §6 manifest) and so a test can ask for the very same band basis.
    """
    return seed_base + layer


def seeded_svd_lowrank(W: Tensor, q: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """``torch.svd_lowrank(W, q)`` with a fixed seed and no lasting RNG effect.

    ``svd_lowrank`` draws its random starting subspace from the *global* RNG (in
    torch 2.11 it takes no ``generator`` kwarg), so an unseeded call makes the
    artifact irreproducible — while a bare ``torch.manual_seed`` would steal the
    caller's random stream.  Save, seed, restore.
    """
    rng_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        return torch.svd_lowrank(W, q=q)
    finally:
        torch.random.set_rng_state(rng_state)


# -- init state ---------------------------------------------------------------


def build_layer_init(
    weights: Mapping[str, Tensor],
    *,
    num_experts: int,
    rank: int,
    layer: int,
    init_scale: float = 0.1,
    d_e: int = 64,
    seed_base: int = DEFAULT_SEED_BASE,
    q: int | None = None,
) -> dict[str, Tensor]:
    """Spectral-band LoRA init + struct embeddings for one decoder layer.

    ``weights`` holds ``gate_proj``/``up_proj``/``down_proj`` as ``[out, in]``
    matrices of any float dtype (cast to fp32 here — the SVD and the LoRA math
    are fp32).  Returns ``experts.{i}.{proj}.{A,B}`` (``A`` ``[r, in]``,
    ``B`` ``[out, r]``) plus ``struct_e`` ``[N, d_e]``, directly consumable by
    :meth:`SecondOrderUpcycledMoeBlock.apply_init`.

    ``q`` (default ``num_experts * rank``) may exceed ``N*r``: only the first
    ``N*r`` singular triplets are assigned, so bands still tile ``[0, N*r)``.
    """
    missing = sorted(set(_PROJ_ORDER) - set(weights))
    unexpected = sorted(set(weights) - set(_PROJ_ORDER))
    if missing or unexpected:
        raise ValueError(
            f"weights must hold exactly {list(_PROJ_ORDER)}; missing={missing} unexpected={unexpected}"
        )
    if num_experts < 1 or rank < 1 or d_e < 1:
        raise ValueError(
            f"num_experts/rank/d_e must be >= 1, got {num_experts}/{rank}/{d_e}"
        )
    if not init_scale > 0:
        raise ValueError(
            f"init_scale must be > 0; {init_scale!r} would zero every B and leave the experts dead"
        )
    q = num_experts * rank if q is None else q
    if q < num_experts * rank:
        raise ValueError(
            f"q={q} < num_experts*rank={num_experts * rank}: the bands would not tile the q-band"
        )
    for proj in _PROJ_ORDER:
        shape = weights[proj].shape
        if len(shape) != 2:
            raise ValueError(f"{proj} weight must be 2-D [out, in], got {tuple(shape)}")
        if q > min(shape):
            raise ValueError(
                f"q={q} exceeds min(dim)={min(shape)} of {proj} weight {tuple(shape)}"
            )

    seed = svd_seed(seed_base, layer)
    state: dict[str, Tensor] = {}
    e = torch.zeros(num_experts, d_e)
    for p_idx, proj in enumerate(_PROJ_ORDER):
        U, S, V = seeded_svd_lowrank(weights[proj].detach().to(torch.float32), q, seed)
        # Struct-embedding side is always the intermediate_size side: gate/up are
        # [I, H] (rows of U), down is [H, I] (rows of V) — spec §6.
        aligned = V if proj == "down_proj" else U
        G = torch.randn(
            aligned.shape[0],
            d_e,
            generator=torch.Generator().manual_seed(seed_base + layer * 3 + p_idx),
        )
        for i in range(num_experts):
            band = slice(i * rank, (i + 1) * rank)
            state[f"experts.{i}.{proj}.A"] = V[:, band].T.contiguous()
            B = U[:, band] * S[band]
            state[f"experts.{i}.{proj}.B"] = (B * init_scale).contiguous()
            # e_i += Σ_{k∈band} √σ_k · (Gᵀ @ vec_k)
            e[i] += (G.T @ aligned[:, band]) @ S[band].sqrt()
    state["struct_e"] = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return state


def orthogonality_report(state: Mapping[str, Tensor], rank: int) -> dict[str, float]:
    """Max-abs deviation from an orthonormal, mutually disjoint band basis.

    Per projection: ``max`` of ``max_i ‖A_i A_iᵀ − I_r‖_maxabs`` and
    ``max_{i≠j} ‖A_i A_jᵀ‖_maxabs``; ``max_abs_dev`` is the max over projections
    (Task 6 aborts the artifact build above 1e-4).
    """
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    found: dict[str, dict[int, Tensor]] = {p: {} for p in _PROJ_ORDER}
    for key, tensor in state.items():
        m = _A_KEY.match(key)
        if m is None:
            continue
        if m.group(2) not in found:
            raise ValueError(f"{key}: unknown projection {m.group(2)!r} (expected {list(_PROJ_ORDER)})")
        found[m.group(2)][int(m.group(1))] = tensor

    sizes = {p: len(b) for p, b in found.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"every projection needs the same expert set, got {sizes}")
    N = sizes[_PROJ_ORDER[0]]
    if N == 0:
        raise ValueError("state holds no experts.{i}.{proj}.A keys")
    expected = set(range(N))
    for proj, bands in found.items():
        if set(bands) != expected:
            gap = sorted(expected - set(bands))
            raise ValueError(f"{proj}: missing experts.{gap}.A (found expert ids {sorted(bands)})")

    eye = torch.eye(rank)
    report: dict[str, float] = {}
    for proj in _PROJ_ORDER:
        A = torch.stack([found[proj][i] for i in range(N)])          # [N, r, in]
        if A.shape[1] != rank:
            raise ValueError(
                f"{proj}: A has {A.shape[1]} rows, expected rank={rank}"
            )
        gram = A.unsqueeze(0) @ A.unsqueeze(1).transpose(-1, -2)     # gram[i, j] = A_i A_jᵀ
        same_band = torch.eye(N, dtype=torch.bool).view(N, N, 1, 1)
        resid = torch.where(same_band, gram - eye, gram)
        report[proj] = float(resid.abs().amax())
    report["max_abs_dev"] = max(report[proj] for proj in _PROJ_ORDER)
    return report


# -- artifact I/O -------------------------------------------------------------


def save_init(
    out_stem: Path, per_layer: Mapping[int, Mapping[str, Tensor]], manifest: Mapping
) -> Path:
    """Write ``<stem>.safetensors`` (flat ``L{layer}.{key}`` fp32) + ``<stem>.json``.

    Tensors are cloned contiguous fp32: safetensors rejects shared or strided
    storage, and the init source weights may be bf16 or mem-mapped views.
    Returns the safetensors path (the manifest is its ``.json`` sibling).
    """
    stem = Path(out_stem)
    if stem.suffix == ".safetensors":
        stem = stem.with_suffix("")
    tensors: dict[str, Tensor] = {}
    for layer in sorted(per_layer):
        for key, tensor in per_layer[layer].items():
            flat = f"L{layer}.{key}"
            if flat in tensors:
                raise ValueError(f"duplicate artifact key {flat}")
            tensors[flat] = tensor.detach().to(torch.float32).contiguous().clone()
    stem.parent.mkdir(parents=True, exist_ok=True)
    path = stem.with_suffix(".safetensors")
    save_file(tensors, str(path))
    # `default=float`: σ spectra and orthogonality numbers may reach here as
    # numpy/torch scalars; json would otherwise refuse to serialise provenance.
    with open(stem.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, default=float)
        fh.write("\n")
    return path


def load_init(path: Path) -> tuple[dict[int, dict[str, Tensor]], dict]:
    """``(per_layer, manifest)`` from a :func:`save_init` artifact pair.

    ``per_layer`` is keyed by layer index with the bare ``experts.…``/``struct_e``
    keys restored, i.e. directly indexable as ``init_state[layer]`` by
    :func:`ferd_moe.install.install_second_order_qwen`.
    """
    p = Path(path)
    stem = p.with_suffix("") if p.suffix == ".safetensors" else p
    st_path, json_path = stem.with_suffix(".safetensors"), stem.with_suffix(".json")
    if not st_path.exists():
        raise FileNotFoundError(f"no init artifact at {st_path}")
    if not json_path.exists():
        raise FileNotFoundError(
            f"{json_path} is missing: the manifest carries rank/seed provenance for {st_path.name}"
        )
    per_layer: dict[int, dict[str, Tensor]] = {}
    with safe_open(str(st_path), framework="pt") as f:
        for key in f.keys():
            m = _LAYER_KEY.match(key)
            if m is None:
                raise ValueError(
                    f"{st_path.name}: key {key!r} lacks the 'L{{layer}}.' prefix save_init writes"
                )
            per_layer.setdefault(int(m.group(1)), {})[m.group(2)] = f.get_tensor(key)
    return per_layer, json.loads(json_path.read_text(encoding="utf-8"))


# -- layer-weight fetch -------------------------------------------------------

# Key spellings for one projection: the checkpoint's own `model.language_model`
# prefix, and the `model.*` spellings an AutoModelForCausalLM load remaps it to
# (same candidate list as scripts/preflight_qwen38_3090.py::sec_svd).
def _candidate_keys(layer: int, proj: str) -> tuple[str, ...]:
    return tuple(
        f"{prefix}layers.{layer}.mlp.{proj}.weight"
        for prefix in ("model.language_model.", "model.model.", "model.")
    )


def _fetch_local_dir(directory: Path, layer: int) -> dict[str, Tensor]:
    """The three projection weights for ``layer``, mmap'd out of a local snapshot."""
    index, single = directory / "model.safetensors.index.json", directory / "model.safetensors"
    if index.exists():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    elif single.exists():
        with safe_open(str(single), framework="pt") as f:
            weight_map = dict.fromkeys(f.keys(), single.name)
    else:
        raise FileNotFoundError(
            f"{directory} is not a safetensors snapshot: no model.safetensors.index.json "
            f"and no model.safetensors"
        )

    want: dict[Path, list[tuple[str, str]]] = {}
    for proj in _PROJ_ORDER:
        key = next((c for c in _candidate_keys(layer, proj) if c in weight_map), None)
        if key is None:
            raise KeyError(
                f"{directory}: no mlp.{proj}.weight for layer {layer}; tried "
                f"{list(_candidate_keys(layer, proj))}"
            )
        want.setdefault(directory / weight_map[key], []).append((proj, key))

    out: dict[str, Tensor] = {}
    for shard, keys in want.items():
        with safe_open(str(shard), framework="pt") as f:
            for proj, key in keys:
                out[proj] = f.get_tensor(key)
    return {proj: out[proj] for proj in _PROJ_ORDER}


def _stream_tensor_from_hub(repo: str, filename: str, key: str) -> "object":
    """Random-access ONE tensor out of a remote safetensors shard via Range GETs.

    Copied from ``scripts/preflight_qwen38_3090.py`` (measured there at wire speed
    on the 3090 box); keep the two in sync rather than forking behaviour.
    """
    import urllib.request
    from huggingface_hub import hf_hub_url

    def _get_range(url: str, rng: str, timeout: float) -> bytes:
        req = urllib.request.Request(
            url, headers={"Range": rng, "User-Agent": "ferd-preflight"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    url = hf_hub_url(repo, filename)
    # header: first 8 bytes little-endian u64 header length, then JSON header
    (hlen,) = struct.unpack("<Q", _get_range(url, "bytes=0-7", 60))
    header = json.loads(_get_range(url, f"bytes=8-{8 + hlen - 1}", 60))
    if key not in header:
        raise KeyError(f"{key} not in {filename}; sample: {list(header)[:5]}")
    off_a, off_b = header[key]["data_offsets"]
    dtype_str = header[key]["dtype"]
    base = 8 + hlen
    body = _get_range(url, f"bytes={base + off_a}-{base + off_b - 1}", 600)
    dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[dtype_str]
    t = torch.frombuffer(bytearray(body), dtype=dt)
    shape = header[key]["shape"]
    return t.view(shape)


def _locate_shard(repo: str, key: str) -> str:
    """Which shard holds ``key`` in ``repo``, per ``model.safetensors.index.json``."""
    import urllib.request
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(repo, "model.safetensors.index.json")
    req = urllib.request.Request(url, headers={"User-Agent": "ferd-preflight"})
    with urllib.request.urlopen(req, timeout=60) as r:
        idx = json.loads(r.read())
    for k in (key, key.replace("model.language_model.", ""),
              "model." + key, "model.language_model." + key):
        if k in idx["weight_map"]:
            return idx["weight_map"][k]
    sample = [k for k in idx["weight_map"] if "gate_proj" in k and "layers.3." in k][:4]
    raise KeyError(f"key variants missing; gate_proj layer3 candidates: {sample}")


def _fetch_from_hub(repo: str, layer: int) -> dict[str, Tensor]:
    """Stream the three projection weights for ``layer`` with HTTP Range reads."""
    out: dict[str, Tensor] = {}
    for proj in _PROJ_ORDER:
        key = _candidate_keys(layer, proj)[0]
        try:
            # `_locate_shard` already tries the `model.*` spellings itself.
            shard = _locate_shard(repo, key)
            out[proj] = _stream_tensor_from_hub(repo, shard, key)
        except KeyError as e:
            raise KeyError(f"{repo}: no mlp.{proj}.weight for layer {layer}: {e}") from e
    return out


def _looks_like_a_local_path(source: str) -> bool:
    """Absolute / ``.``, ``~``-rooted or drive-lettered: a path, not a Hub repo id.

    A typo'd ``--checkpoint`` must fail as a path, not silently turn into a Hub
    repo id and start downloading the default model.
    """
    return (
        source.startswith((".", "~", "/", "\\"))
        or "\\" in source
        or Path(source).is_absolute()
    )


def fetch_layer_weights(source: str, layer: int, *, repo: str = DEFAULT_REPO) -> dict[str, Tensor]:
    """``{gate_proj, up_proj, down_proj}`` for ``layer`` of a local snapshot or the Hub.

    ``source`` is read as a directory when it exists, otherwise as a Hub repo id
    (``repo`` overrides it, for callers that hold only a snapshot path).
    Returned tensors keep the on-disk dtype; :func:`build_layer_init` upcasts.
    """
    path = Path(source)
    if path.is_dir():
        return _fetch_local_dir(path, layer)
    if _looks_like_a_local_path(source):
        raise FileNotFoundError(f"{source}: no such snapshot directory")
    return _fetch_from_hub(repo if repo != DEFAULT_REPO else source, layer)


def fetch_layer_weights_stream(repo: str, layer: int) -> dict[str, Tensor]:
    """:func:`fetch_layer_weights` without the local probe: always Hub Range reads."""
    return _fetch_from_hub(repo, layer)
