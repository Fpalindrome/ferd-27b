# -*- coding: utf-8 -*-
"""One-time SVD init artifact for the Qwen3.8-27B full-attention layers (spec §6, T2).

CPU-only and memory-lean: each target layer's three MLP projections are mmap-read
out of the local snapshot by :func:`ferd_moe.svd_init.fetch_layer_weights`, turned
into the spectral-band LoRA + struct-embedding state by ``build_layer_init``,
gated on orthonormality, then dropped — the only thing that accumulates across
layers is the ~35 MB/layer of ``A``/``B``/``struct_e`` state that the single
``save_init`` write at the end needs.

All-or-nothing: every layer's :func:`orthogonality_report` must clear
``ORTHO_GATE`` *before* any artifact is touched, so a run either writes a
complete ``init_N{n}_r{r}.safetensors`` + manifest covering the whole
``--layers`` list or exits nonzero leaving nothing behind.

Determinism: the bands come from ``svd_seed(seed_base, layer) == seed_base +
layer``, the very seed ``build_layer_init`` feeds ``seeded_svd_lowrank``, so the
manifest's ``sigma_top`` is literally the spectrum the bands were cut from — the
``gate_proj`` weight, fp32, ``q`` bands (gate/up are the projections whose
``U`` side carries the struct-embedding key material, spec §6).

Writes into ``--out-dir`` (default ``runs/init``, git-ignored):

* ``init_N{n}_r{r}.safetensors`` + ``.json`` manifest — Task 8's ``--init``
  input, read back with ``ferd_moe.svd_init.load_init``.
* ``init_report.json`` — struct-embedding cosine matrices, per-expert Δ spectra,
  per-layer orthogonality devs: the numbers spec §6 acceptance is judged on.
* ``init_stances.png`` — ``N×N`` cosine heatmap of the *layer-mean* struct
  matrix (per-layer matrices are in the report; the mean is what is plotted).

Usage (repo root; the 16 default layers take ≈30 s on one CPU core — 1.5 s per
layer once the snapshot's shards are in the page cache, ~8 s for the first)::

    python scripts/svd_init_qwen38.py                 # auto layers from config.json
    python scripts/svd_init_qwen38.py --layers 3      # smoke
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: the training box never opens a figure window
import matplotlib.pyplot as plt  # noqa: E402  (Agg must be set first)
import torch
from torch import Tensor

from ferd_moe.svd_init import (
    DEFAULT_SEED_BASE,
    build_layer_init,
    fetch_layer_weights,
    load_init,
    orthogonality_report,
    save_init,
    seeded_svd_lowrank,
    svd_seed,
)

DEFAULT_CHECKPOINT = (
    "C:/Users/fredn/.cache/huggingface/hub/"
    "models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
)
# Spec §6 / Task 5: max-abs deviation of ``A_i A_jᵀ`` from the disjoint
# orthonormal band basis.  1e-4 is ~100× the ~1e-6 a healthy fp32 band build
# measures, so tripping it means the SVD basis is genuinely wrong, not tired.
ORTHO_GATE = 1e-4
# Spec §6: independent experts must start near-orthogonal in observation space.
# Not an abort condition — the acceptance value the run is judged (and logged) on.
#
# Scale check for whoever reads this gate: ``struct_e`` rows are unit vectors in
# ``d_e = 64`` built from a fixed Gaussian projection of near-disjoint spectral
# bands, so a healthy pair cosine is ~N(0, 1/d_e) — std 0.125.  The *worst* of
# the N(N-1)/2 = 28 pairs therefore lands near 2.6 std ≈ 0.33 by construction;
# the max alone cannot sit "well below 0.3" at these N and d_e, which is why the
# run logs the whole distribution (mean, p95, pairs over target) next to it.
OFFDIAG_TARGET = 0.3
STRUCT_COSINE_NOTE = (
    "cosines of struct_e rows read back from the artifact with load_init; "
    "'struct_cosine_mean' averages the per-layer matrices and is the matrix "
    "plotted by init_stances.png"
)
DELTA_NOTE = (
    "top-5 of the (at most rank) nonzero singular values of Delta_i = B_i @ A_i "
    "of the built state; init_scale is baked into B (spec §5.6), so these are "
    "the spectra actually injected at step 0"
)


# -- CLI ----------------------------------------------------------------------


def auto_layers(checkpoint: str) -> list[int]:
    """Full-attention layer indices straight from the snapshot's ``config.json``.

    ``Qwen3_5TextConfig`` derives ``layer_types`` from ``full_attention_interval``
    (spec §7): layer ``L`` is full-attention iff ``(L + 1) % interval == 0``,
    i.e. ``interval - 1, 2*interval - 1, …`` → ``[3, 7, …, 63]`` for the pinned
    64-layer / interval-4 checkpoint.  The 1-indexed arithmetic is done in one
    place so the artifact targets match what the installer discovers at load.
    """
    config_path = Path(checkpoint) / "config.json"
    if not config_path.is_file():
        raise SystemExit(
            f"--layers auto needs config.json in {checkpoint!r}; pass --layers 3,7,… explicitly"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    interval, n_layers = text.get("full_attention_interval"), text.get("num_hidden_layers")
    if not interval or not n_layers:
        raise SystemExit(
            f"{config_path}: no full_attention_interval/num_hidden_layers; "
            "pass --layers 3,7,… explicitly"
        )
    return [L for L in range(int(n_layers)) if (L + 1) % int(interval) == 0]


def parse_layers(spec: str, checkpoint: str) -> list[int]:
    """``"auto"`` → :func:`auto_layers`; else a sorted, de-duplicated CSV."""
    if spec.strip().lower() == "auto":
        return auto_layers(checkpoint)
    try:
        layers = sorted({int(tok) for tok in spec.split(",") if tok.strip()})
    except ValueError as e:
        raise SystemExit(f"--layers {spec!r} is not 'auto' or a comma-separated int list") from e
    if not layers:
        raise SystemExit(f"--layers {spec!r} selects no layers")
    if min(layers) < 0:
        raise SystemExit(f"--layers {spec!r} holds a negative layer index")
    return layers


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="local safetensors snapshot dir, or a Hub repo id (default: the pinned Qwen3.8-27B cache path)",
    )
    ap.add_argument(
        "--layers",
        default="auto",
        help="'auto' = full-attention layers from the checkpoint config, or e.g. '3' / '3,7,11' (default: auto)",
    )
    ap.add_argument("--n", type=int, default=8, help="experts per layer (default: 8)")
    ap.add_argument("--r", type=int, default=16, help="LoRA rank per expert (default: 16)")
    ap.add_argument(
        "--q",
        type=int,
        default=None,
        help="svd_lowrank rank; must be >= n*r, only the first n*r bands are assigned (default: n*r)",
    )
    ap.add_argument("--init-scale", type=float, default=0.1, help="s_init folded into every B (default: 0.1)")
    ap.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE, help=f"default: {DEFAULT_SEED_BASE}")
    ap.add_argument("--out-dir", default="runs/init", help="artifact + report directory (default: runs/init)")
    return ap.parse_args(argv)


# -- per-layer numerics -------------------------------------------------------


def _sig(x: float, digits: int = 6) -> float:
    """Compact JSON-friendly float (``%.6g``) — the report stays under 100 kB."""
    return float(f"{float(x):.{digits}g}")


def _gate(report: dict[str, float], layer: int) -> None:
    """Hard spec §6 gate; an ``AssertionError`` here exits nonzero with no artifact.

    Runs for every layer before ``save_init`` is reached, so one bad band basis
    cannot produce a half-written init that Task 8 later trains on.
    """
    dev = report["max_abs_dev"]
    assert dev < ORTHO_GATE, (
        f"layer {layer}: orthogonality max_abs_dev {dev:.3e} >= {ORTHO_GATE:.0e} "
        f"(gate/up/down {report['gate_proj']:.3e}/{report['up_proj']:.3e}/{report['down_proj']:.3e}); "
        "the band basis is not orthonormal -- aborting before writing anything"
    )


def gate_proj_sigma(weights: dict[str, Tensor], layer: int, q: int, seed_base: int) -> list[float]:
    """``sigma_1..sigma_q`` of ``gate_proj`` from the band build's own SVD seed.

    Re-running :func:`seeded_svd_lowrank` with ``svd_seed(seed_base, layer)`` —
    the seed ``build_layer_init`` uses for all three projections — records the
    spectrum the bands were actually cut from rather than an unseeded re-run
    that would only agree to random-subspace tolerance.
    """
    _, S, _ = seeded_svd_lowrank(weights["gate_proj"].detach().to(torch.float32), q, svd_seed(seed_base, layer))
    return [_sig(s) for s in S[:q]]


def delta_top_spectrum(state: dict[str, Tensor], num_experts: int, rank: int, top: int = 5) -> dict[str, dict[str, list[float]]]:
    """Top-``top`` singular values of every expert's ``Delta_i = B_i @ A_i``.

    ``Delta_i`` is ``[out, in]`` and rank ≤ ``rank`` (≤ 356 MB fp32 to
    materialise just to call ``svdvals``), so the spectrum comes from an exact
    ``rank×rank`` Gram: with ``B = Q R`` (reduced QR, ``Qᵀ Q = I``),
    ``Delta = Q (R A)`` and the nonzero singular values of ``Delta`` are those of
    ``R A``, i.e. ``sqrt(eigvalsh(R A Aᵀ Rᵀ))`` — symmetric PSD, and no
    orthonormality of ``A`` is assumed beyond what ``_gate`` just verified.
    """
    out: dict[str, dict[str, list[float]]] = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        per_expert: dict[str, list[float]] = {}
        for i in range(num_experts):
            A, B = state[f"experts.{i}.{proj}.A"], state[f"experts.{i}.{proj}.B"]
            R = torch.linalg.qr(B).R
            gram = R @ A @ A.T @ R.T
            ev = torch.linalg.eigvalsh(0.5 * (gram + gram.T)).flip(0).clamp_min(0).sqrt()
            per_expert[str(i)] = [_sig(s) for s in ev[:top]]
        out[proj] = per_expert
    return out


# -- struct-embedding diagnostics --------------------------------------------


def cosine_matrix(e: Tensor) -> list[list[float]]:
    """``N×N`` cosine matrix of ``struct_e`` rows (they are unit-norm already)."""
    en = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    c = en @ en.T
    return [[_sig(c[i, j]) for j in range(c.shape[1])] for i in range(c.shape[0])]


def max_off_diagonal(matrix: list[list[float]]) -> float:
    return max((abs(v) for i, row in enumerate(matrix) for j, v in enumerate(row) if i != j), default=0.0)


def cosine_stats(matrices: list[list[list[float]]]) -> dict[str, float | int]:
    """Distribution of the unordered off-diagonal cosines over ``matrices``.

    The spec §6 target is on the *pair* statistic, so the headline max is
    published with the shape around it — mean, p95 and how many of the
    ``N(N-1)/2`` pairs per layer actually reach the target.
    """
    off = sorted(
        abs(m[i][j]) for m in matrices for i in range(len(m)) for j in range(i + 1, len(m))
    )
    return {
        "pairs": len(off),
        "max_abs": _sig(off[-1], 4),
        "mean_abs": _sig(sum(off) / len(off), 4),
        "p95_abs": _sig(off[min(len(off) - 1, int(0.95 * len(off)))], 4),
        "pairs_at_or_over_target": sum(1 for v in off if v >= OFFDIAG_TARGET),
    }


def mean_matrix(matrices: list[list[list[float]]]) -> list[list[float]]:
    n = len(matrices[0])
    return [[_sig(sum(m[i][j] for m in matrices) / len(matrices)) for j in range(n)] for i in range(n)]


def stance_heatmap(matrix: list[list[float]], path: Path, title: str, clim: float) -> None:
    """One ``N×N`` cosine heatmap, colour scaled to the *off-diagonal* spread.

    Scaling on the matrix max would scale on the diagonal (=1) and wash every
    pair out to white, which is exactly the structure this figure exists to
    show, so ``clim`` is the caller's off-diagonal maximum (passed twice,
    symmetric, because a negative cosine is as much a collision as a positive).
    """
    m = torch.tensor(matrix, dtype=torch.float32)
    lim = max(float(clim), 1e-3)
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    img = ax.imshow(m.numpy(), cmap="coolwarm", vmin=-lim, vmax=lim)
    bar = fig.colorbar(
        img, ax=ax, fraction=0.046, pad=0.04, ticks=[-lim, -lim / 2, 0.0, lim / 2, lim], format="%.4f"
    )
    bar.set_label(r"$\cos(e_i, e_j)$  (scale clipped at plotted off-diagonal max)")
    ax.set_xticks(range(m.shape[1]))
    ax.set_yticks(range(m.shape[0]))
    ax.set_xlabel("expert j")
    ax.set_ylabel("expert i")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")  # tight: the title never clips
    plt.close(fig)


# -- run ----------------------------------------------------------------------


def run(a: argparse.Namespace) -> dict:
    layers = parse_layers(a.layers, a.checkpoint)
    q = a.n * a.r if a.q is None else a.q
    if q < a.n * a.r:
        raise SystemExit(f"--q {q} < n*r={a.n * a.r}: the bands would not tile the q-band")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"init_N{a.n}_r{a.r}"
    print(
        f"svd_init: {len(layers)} layers {layers} n={a.n} r={a.r} q={q} "
        f"init_scale={a.init_scale} seed_base={a.seed_base}\n  checkpoint={a.checkpoint}",
        flush=True,
    )

    per_layer: dict[int, dict[str, Tensor]] = {}
    sigma_top: dict[int, list[float]] = {}
    ortho: dict[int, dict[str, float]] = {}
    delta_spec: dict[int, dict] = {}
    for layer in layers:
        t0 = time.perf_counter()
        weights = fetch_layer_weights(a.checkpoint, layer)
        shapes = {p: tuple(w.shape) for p, w in weights.items()}
        state = build_layer_init(
            weights,
            num_experts=a.n,
            rank=a.r,
            layer=layer,
            init_scale=a.init_scale,
            seed_base=a.seed_base,
            q=q,
        )
        report = orthogonality_report(state, a.r)
        _gate(report, layer)
        sigma_top[layer] = gate_proj_sigma(weights, layer, q, a.seed_base)
        delta_spec[layer] = delta_top_spectrum(state, a.n, a.r)
        per_layer[layer] = state
        del weights, state
        ortho[layer] = dict(report)
        print(
            f"  layer {layer:>2}: dev={report['max_abs_dev']:.3e} "
            f"sigma_top=[{sigma_top[layer][0]:.4g} ... {sigma_top[layer][-1]:.4g}] "
            f"shapes={shapes['gate_proj']}/{shapes['down_proj']} in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    st_path = save_init(stem, per_layer, _manifest(a, layers, q, sigma_top, ortho))
    print(f"  wrote {st_path.name} ({st_path.stat().st_size / 2**20:.1f} MiB) + {stem.name}.json", flush=True)

    # Diagnostics read the written artifact, not the in-memory state: they then
    # describe exactly what Task 8's `load_init` will train on.
    loaded, _ = load_init(st_path)
    cosines = {L: cosine_matrix(loaded[L]["struct_e"]) for L in sorted(loaded)}
    ordered = [cosines[L] for L in sorted(cosines)]
    mean = mean_matrix(ordered)
    stats_all, stats_mean = cosine_stats(ordered), cosine_stats([mean])
    max_offdiag = float(stats_all["max_abs"])
    per_layer_offdiag = {L: _sig(max_off_diagonal(c), 4) for L, c in cosines.items()}
    png = out_dir / "init_stances.png"
    stance_heatmap(
        mean,
        png,
        f"struct_e cosine · mean of {len(ordered)} layers\n"
        f"off-diag |cos|: plotted max {stats_mean['max_abs']:.3f} · worst pair over all layers "
        f"{max_offdiag:.3f} · target < {OFFDIAG_TARGET}",
        stats_mean["max_abs"],
    )

    report_json = {
        "model": a.checkpoint,
        "layers": layers,
        "n": a.n,
        "rank": a.r,
        "q": q,
        "init_scale": a.init_scale,
        "seed_base": a.seed_base,
        "gates": {"orthogonality_max_abs_dev": ORTHO_GATE, "max_offdiag_cosine_target": OFFDIAG_TARGET},
        "max_orthogonality_dev": max(r["max_abs_dev"] for r in ortho.values()),
        "orthogonality": {L: ortho[L] for L in sorted(ortho)},
        "struct_cosine_per_layer": {L: cosines[L] for L in sorted(cosines)},
        "struct_cosine_mean": mean,
        "struct_cosine_note": STRUCT_COSINE_NOTE,
        "max_offdiag_cosine": max_offdiag,
        "struct_cosine_stats_all_layers": stats_all,
        "struct_cosine_stats_mean_matrix": stats_mean,
        "max_offdiag_cosine_per_layer": {L: per_layer_offdiag[L] for L in sorted(per_layer_offdiag)},
        "delta_top_singular_values": {L: delta_spec[L] for L in sorted(delta_spec)},
        "delta_note": DELTA_NOTE,
        "artifact": {"safetensors": st_path.name, "manifest": f"{stem.name}.json"},
    }
    report_path = out_dir / "init_report.json"
    report_path.write_text(json.dumps(report_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    dev = report_json["max_orthogonality_dev"]
    dev_ok, cos_ok = dev < ORTHO_GATE, max_offdiag < OFFDIAG_TARGET
    print(
        f"ACCEPTANCE layers={len(layers)} orthogonality_max_dev={dev:.3e} gate={ORTHO_GATE:.0e} "
        f"{'PASS' if dev_ok else 'FAIL'}",
        flush=True,
    )
    print(
        f"ACCEPTANCE struct off-diagonal cosine: max={max_offdiag:.4f} target<{OFFDIAG_TARGET} "
        f"{'PASS' if cos_ok else 'MISS'} | mean|cos|={stats_all['mean_abs']:.4f} "
        f"p95={stats_all['p95_abs']:.4f} pairs_over_target={stats_all['pairs_at_or_over_target']}/{stats_all['pairs']} "
        f"| mean-matrix max={stats_mean['max_abs']:.4f}",
        flush=True,
    )
    print(
        f"artifacts: {st_path.name} {st_path.stat().st_size / 2**20:.1f} MiB | "
        f"{report_path.name} {report_path.stat().st_size / 1024:.1f} KiB | {png.name}",
        flush=True,
    )
    return report_json


def _manifest(a: argparse.Namespace, layers: list[int], q: int, sigma_top: dict, ortho: dict) -> dict:
    """Spec §6 manifest.

    The two ``*_seed_formula`` strings pin the seeds the artifact was cut with
    (the struct-embedding one differs from the spec §6 prose; the implementation
    in ``ferd_moe.svd_init.build_layer_init`` is authoritative — SDD ledger note).
    """
    return {
        "model": a.checkpoint,
        "layers": layers,
        "n": a.n,
        "rank": a.r,
        "q": q,
        "init_scale": a.init_scale,
        "seed_base": a.seed_base,
        "sigma_top": {L: sigma_top[L] for L in sorted(sigma_top)},
        "orthogonality_max_dev": {L: ortho[L]["max_abs_dev"] for L in sorted(ortho)},
        "struct_e_seed_formula": "seed_base + layer*3 + p_idx (gate=0,up=1,down=2)",
        "svd_seed_formula": "seed_base + layer (all three projections)",
    }


if __name__ == "__main__":
    run(parse_args())
