"""PPL matrix + determinism + specialization heatmaps for the upcycled 27B MoE.

Brief: .superpowers/sdd/2026-11-20-second-order-moe-upcycling/task-9-brief.md
Runbook: docs/superpowers/plans/2026-11-21-gpu-runbook.md  (make eval-func / eval-t3)

Single process, single model load, pinned config order (design §9 — the
installed trunk is numerically identical to the baseline, so dense is measured
after install and full last, after adapters load):

    baseline (uninstalled NF4 trunk)
      -> install_second_order_qwen (struct init; zero-adapter state)
      -> dense   (set_dense_only(True): block forward == trunk(x) exactly)
      -> load adapters.pt (param.copy_; block-owned tensors only — no
         autopoietic names; §7/§8: those buffers never enter the checkpoint)
      -> full    (set_dense_only(False))

Each measured pass is preceded by ``model.set_autopoietic_reset()`` and
``torch.manual_seed(seed)`` so passes are order-independent and reproducible.
The ``full`` config is measured TWICE; the fp64 sharded sums (Σ NLL / Σ tokens,
masked positions excluded) must be bitwise equal or the run prints
``DETERMINISM FAIL`` and exits nonzero.

Gates (summary.json ``gates`` + exit code; red values at 5-step smoke are
EXPECTED — the script must still run end-to-end and never crash):

    ppl_*        PPL(full) - PPL(ref) <= 0.15 for ref in {dense, baseline},
                 on BOTH datasets (WikiText-2 test split and the first
                 --c4-tokens tokens of the C4 en validation split). A ref
                 measured in the same process is used if present, else a prior
                 runs/eval/ppl_<config>.json with the same --seq. Refs the
                 chosen --configs never produce -> gate status "skipped"
                 (never a failure), so `make eval-func` step 1 exits 0.
    determinism  the full double pass above.
    h_mean       final-100-step mean H_mean of --train-log >= 0.85.  H_mean is
                 ALREADY normalized by log2 N in diagnostics (uniform = 1.0).
    max_share    final-100-step mean max_share_mean <= 0.50.
    stance_cos   per-layer mean pairwise cosine of observer banks <= 0.30
                 (diagnostics.mean_pairwise_cosine; one probe batch, eval mode
                 exactly like every measured pass).

Artifacts under --out: ppl_baseline.json / ppl_dense.json / ppl_full.json,
util_layer{L}.png (expert utilization top-share heatmap from forward hooks
reading block.last_mask), rel_mem.png, summary.json.

Exit codes: 0 = every gate pass/skipped; 1 = a gate failed or determinism
broke; 2 = usage/config error (no CUDA, bad --configs, missing adapters for
full, unusable init artifact).  OOM at --seq with --seq-fallback < seq: clean
CUDA teardown + exactly one re-exec of the same command line with
--seq-fallback 0 (same pattern as scripts/train_qwen38_3090.py; no loops).
"""
from __future__ import annotations

import os

# Must precede the first torch import; the allocator reads this at first CUDA
# use, and setdefault keeps an explicit shell value authoritative (same rule
# as scripts/train_qwen38_3090.py).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering for the heatmap artifacts
import matplotlib.pyplot as plt  # noqa: E402  (after backend selection)
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

# A redirected PowerShell stdout inherits the ANSI console codepage (cp1252),
# which cannot encode the "Σ" in the PPL/determinism lines and crashed eval-t3
# *after* a full baseline pass (2026-11-22).  Pin UTF-8: no printable glyph may
# kill a multi-hour GPU run.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import ferd_moe  # noqa: E402
from ferd_moe import find_decoder_layers, set_dense_only  # noqa: E402
from ferd_moe.diagnostics import mean_pairwise_cosine  # noqa: E402
from ferd_moe.svd_init import load_init  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# Mirrors scripts/train_qwen38_3090.py ADAPTER_KEYS verbatim (same repo, same
# artifact): every block-owned tensor the run owns — the trainable observers /
# LoRA factors, the fixed routing projections W_q / W_k (§5 deviation 6), and
# struct_e, frozen §6 key material that is registered as a buffer and must still
# round-trip through the artifact (final review F3).  load_adapters asserts the
# file's key set equals this tuple — the allowlist is checked, not assumed.
ADAPTER_KEYS = (
    "observers",
    "W_q",
    "W_k",
    "lora_A_gate",
    "lora_B_gate",
    "lora_A_up",
    "lora_B_up",
    "lora_A_down",
    "lora_B_down",
    "struct_e",
)
# Mirrors scripts/train_qwen38_3090.py AUTOPOIETIC_KEYS: §7/§8 state that must
# never enter adapters.pt.  load_adapters fails loudly on any of these names.
AUTOPOIETIC_KEYS = ("ema_win", "rel_mem", "diag_win_counts",
                    "ema_win_prev", "rel_mem_prev", "last_mask")

# Gate thresholds (brief §"Gates").
PPL_GATE = 0.15
H_FRACTION = 0.85
MAX_SHARE_GATE = 0.50
STANCE_COS_GATE = 0.30
TRAIN_LOG_WINDOW = 100
DETERMINISM_SEED = 20261120

CONFIG_ORDER = ("baseline", "dense", "full")
DATASETS = ("wikitext2", "c4")

# Internal sentinel from _eval_phases when the pass died on CUDA OOM; distinct
# from every exit code so a gate failure (1) can never trigger a re-exec.
OOM_RETRY_CODE = 3


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _usage_error(message: str):
    """Print a message and exit with code 2.

    NOT ``raise SystemExit(2, msg)``: CPython's SystemExit only honours the code
    for a single argument — with two it prints the tuple and exits **1**, which
    would break the documented exit-code contract (2 = usage/config error).
    """
    print(message, file=sys.stderr)
    raise SystemExit(2)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="PPL matrix (baseline/dense/full) + determinism + specialization heatmaps")
    p.add_argument("--checkpoint", default=None,
                   help="base model dir (default: runs/checkpoint/qwen38_fp4 or QWEN38_CHECKPOINT)")
    p.add_argument("--init", default="runs/init/init_N8_r16.safetensors",
                   help="struct-init artifact (same file as training)")
    p.add_argument("--adapters", default="runs/train/adapters.pt")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--seq-fallback", type=int, default=1024,
                   help="re-exec once at this seq after OOM; 0 disables retry")
    p.add_argument("--configs", default="baseline,dense,full",
                   help="comma list subset/order of baseline,dense,full")
    p.add_argument("--wikitext", default="Salesforce/wikitext",
                   help="WikiText-2 dataset repo (config wikitext-2-raw-v1, test split)")
    p.add_argument("--c4-tokens", type=int, default=65536,
                   help="token count streamed from the C4 en validation split")
    p.add_argument("--out", default="runs/eval")
    p.add_argument("--data-dir", default="runs/data")
    p.add_argument("--seed", type=int, default=DETERMINISM_SEED)
    p.add_argument("--train-log", default=None,
                   help="training log.jsonl for the H_mean/max_share gates")
    p.add_argument("--probe-windows", type=int, default=4,
                   help="windows in the specialization probe batch (heatmaps/stance gate)")
    p.add_argument("--no-4bit", action="store_true",
                   help="bf16 weights instead of NF4 (smoke fallback; changes all PPLs)")
    return p.parse_args(argv)


def default_checkpoint(args) -> str:
    run = REPO_ROOT / "runs" / "checkpoint" / "qwen38_fp4"
    if run.exists():
        return str(run)
    env = os.environ.get("QWEN38_CHECKPOINT", "")
    if env:
        return env
    _usage_error("[eval] no checkpoint: pass --checkpoint or set QWEN38_CHECKPOINT")


def validate_configs(text: str):
    """--configs -> deduplicated order-preserving list; canonical order enforced.

    Any input order is accepted but passes always run baseline -> dense -> full
    (the install/load state machine below fixes that order); duplicates are a
    usage error to avoid silently double-paying for a pass.
    """
    picked, seen = [], set()
    for name in text.split(","):
        name = name.strip()
        if not name:
            continue
        if name not in CONFIG_ORDER:
            _usage_error(f"[eval] --configs: unknown config {name!r}; valid: {','.join(CONFIG_ORDER)}")
        if name in seen:
            _usage_error(f"[eval] --configs: duplicate config {name!r}")
        seen.add(name)
        picked.append(name)
    if not picked:
        _usage_error("[eval] --configs: empty")
    return [c for c in CONFIG_ORDER if c in picked]


# ---------------------------------------------------------------------------
# Data — eval streams only; the training split is never touched here
# ---------------------------------------------------------------------------
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
C4_REPO = "allenai/c4"
C4_CONFIG = "en"


def _load_stream_cache(path: Path, dataset: str, tokenizer: str):
    """Validated cached token stream, or None when the cache is absent.

    Shape/integrity damage and a stream that does not match the *requested*
    dataset or tokenizer are hard errors: token ids are tokenizer- and
    corpus-specific, and silently reusing a mismatched stream would quietly
    invent PPL numbers for the wrong data (same discipline as the training
    cache in scripts/train_qwen38_3090.py).
    """
    if not path.exists():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=True)
    ids = blob["input_ids"]
    if ids.dim() != 2 or ids.shape[0] != 1 or int(blob["n_tokens"]) != int(ids.numel()):
        raise ValueError(f"corrupt data cache {path}: shape {tuple(ids.shape)} "
                         f"vs n_tokens {blob.get('n_tokens')}")
    if blob.get("dataset") != dataset:
        raise ValueError(f"cache {path} was built from {blob.get('dataset')!r}, not "
                         f"{dataset!r}; delete it and re-run")
    if blob.get("tokenizer") != tokenizer:
        raise ValueError(f"cache {path} was tokenized by {blob.get('tokenizer')!r}, not "
                         f"{tokenizer!r}; token ids are not portable across tokenizers, "
                         "delete the cache and re-run")
    return ids


def _save_stream_cache(path: Path, ids: torch.Tensor, dataset: str, tokenizer: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"input_ids": ids, "n_tokens": int(ids.numel()), "dataset": dataset,
                "tokenizer": tokenizer}, tmp)
    tmp.replace(path)


def build_or_load_wikitext_test(args, tokenizer) -> torch.Tensor:
    """WikiText-2 **test** split (never trained on) as one [1, n] int64 stream.

    Documents are joined with a blank line and tokenized once — the identical
    packing the training cache uses — so the eval stream differs from the
    training stream only in the split, and one cache serves any ``--seq``
    (windows are cut at runtime by :func:`window_starts`).
    """
    cache = Path(args.data_dir) / "wikitext2_test.pt"
    label = f"{args.wikitext}:{WIKITEXT_CONFIG}:test"
    ids = _load_stream_cache(cache, label, str(args.checkpoint))
    if ids is not None:
        print(f"[data] cache hit {cache}: {ids.numel():,} tokens (test split)", flush=True)
        return ids
    from datasets import load_dataset
    print(f"[data] building {cache} from {args.wikitext}:{WIKITEXT_CONFIG} test (network)",
          flush=True)
    ds = load_dataset(args.wikitext, WIKITEXT_CONFIG, split="test")
    text = "\n\n".join(ex["text"] for ex in ds if ex["text"].strip())
    ids = torch.tensor(tokenizer(text)["input_ids"], dtype=torch.long).view(1, -1)
    _save_stream_cache(cache, ids, label, str(args.checkpoint))
    print(f"[data] wrote {cache}: {ids.numel():,} tokens", flush=True)
    return ids


def build_or_load_c4_val(args, tokenizer) -> torch.Tensor:
    """First ``--c4-tokens`` tokens of the C4 en **validation** split, streamed.

    Streaming stops once the TRUE per-document token count (documents joined
    with a blank line, one final tokenization — same packing rule as WikiText
    here and the training script) reaches the request; per-doc sums and the
    joined encoding can differ by a few boundary tokens, so the stream then
    tops up from the same iterator until the joined encoding really holds the
    request, and the result is truncated to exactly ``--c4-tokens``.
    The cache key contains the token
    count because it is part of the measured contract; requesting a different
    count builds a different cache instead of reinterpreting an old one.
    """
    cache = Path(args.data_dir) / f"c4_{C4_CONFIG}_val_{args.c4_tokens}.pt"
    label = f"{C4_REPO}:{C4_CONFIG}:validation:{args.c4_tokens}"
    ids = _load_stream_cache(cache, label, str(args.checkpoint))
    if ids is not None:
        if int(ids.numel()) != args.c4_tokens:
            raise ValueError(f"cache {cache} holds {ids.numel():,} tokens but "
                             f"--c4-tokens {args.c4_tokens} was requested (the earlier "
                             "stream was exhausted); delete it or lower --c4-tokens")
        print(f"[data] cache hit {cache}: {ids.numel():,} tokens (c4 validation)", flush=True)
        return ids
    from datasets import load_dataset
    print(f"[data] streaming {C4_REPO}:{C4_CONFIG} validation for {args.c4_tokens:,} tokens",
          flush=True)
    docs, true_tokens = [], 0
    stream = iter(load_dataset(C4_REPO, C4_CONFIG, split="validation", streaming=True))
    while true_tokens < args.c4_tokens:
        ex = next(stream, None)
        if ex is None:
            break
        text = ex.get("text", "")
        if not text.strip():
            continue
        docs.append(text)
        # TRUE per-document token counts: the old len(text)//3 heuristic
        # over-counted (production Qwen tokenizer ~4.34 chars/token on English
        # prose), so the loop broke early and the exact guard below aborted the
        # whole eval with "yielded only N tokens" on any real corpus.
        true_tokens += len(tokenizer(text)["input_ids"])
    ids = torch.tensor(tokenizer("\n\n".join(docs))["input_ids"], dtype=torch.long).view(1, -1)
    while int(ids.numel()) < args.c4_tokens:
        # per-doc sums and the joined encoding differ by a few separator/
        # boundary tokens; top up from the live stream instead of trusting
        # either count.
        ex = next(stream, None)
        if ex is None:
            raise ValueError(f"C4 validation stream yielded only {ids.numel():,} tokens of "
                             f"the requested {args.c4_tokens:,}; lower --c4-tokens")
        text = ex.get("text", "")
        if not text.strip():
            continue
        docs.append(text)
        ids = torch.tensor(tokenizer("\n\n".join(docs))["input_ids"], dtype=torch.long).view(1, -1)
    ids = ids[:, :args.c4_tokens].contiguous()
    _save_stream_cache(cache, ids, label, str(args.checkpoint))
    print(f"[data] wrote {cache}: {ids.numel():,} tokens", flush=True)
    return ids


def window_starts(data: torch.Tensor, seq: int, name: str) -> list[int]:
    """Non-overlapping full ``seq`` windows from offset 0; remainder dropped.

    ``seq`` tokens carry ``seq-1`` prediction targets: a forward gets
    ``input_ids = w[:-1]`` and ``labels = w[1:]`` (the ``-100``-masking of the
    shifted labels lives inside the model's CE; here nothing is ignored, so
    Σ(tokens) is exactly ``windows * (seq-1)``).
    """
    n = int(data.shape[1]) // seq
    if n < 1:
        raise ValueError(f"{name}: {data.shape[1]:,} tokens < one {seq}-token window; "
                         "lower --seq or grow --c4-tokens")
    if n < 2:
        print(f"[data] WARNING: {name} yields only {n} window(s) of {seq} tokens", flush=True)
    return [i * seq for i in range(n)]


# ---------------------------------------------------------------------------
# Passes: reset, seed, sharded fp64 PPL
# ---------------------------------------------------------------------------
def slice_window(data: torch.Tensor, start: int, seq: int):
    window = data[0, start:start + seq]
    return window[:-1].unsqueeze(0), window[1:].unsqueeze(0)


def prepare_pass(model, seed: int) -> None:
    """Every measured pass starts from a zeroed autopoietic clock and a fixed RNG.

    The baseline pass runs *before* ``install_second_order_qwen``, and only the
    installer attaches ``model.set_autopoietic_reset``; the hasattr guard is
    exact, not defensive — before install no block exists, and freshly
    constructed blocks start at zero state by construction (§5.5).
    """
    reset = getattr(model, "set_autopoietic_reset", None)
    if reset is not None:
        reset()
    torch.manual_seed(seed)


@torch.no_grad()
def eval_pass(model, data: torch.Tensor, starts: list[int], seq: int, label: str) -> dict:
    """Sharded PPL over full windows: ``exp(sum(NLL)/sum(tokens))``, fp64 sums.

    Per window the model returns the CE mean over its ``seq-1`` targets; the
    sum is accumulated in Python floats (fp64) weighted by the true token count
    so long and short streams are comparable, and the fp64 ΣNLL is returned
    alongside the PPL — the determinism gate compares those sums with ``==``,
    not the rounded exponents.
    """
    model.eval()
    total_nll, tokens = 0.0, 0
    for start in starts:
        ids, labels = slice_window(data, start, seq)
        loss = model(input_ids=ids, labels=labels).loss
        value = float(loss)
        if not math.isfinite(value):
            raise RuntimeError(f"{label}: non-finite loss {value} in window @{start}")
        total_nll += value * (seq - 1)
        tokens += seq - 1
    mean_nll = total_nll / tokens
    return {"ppl": math.exp(mean_nll), "mean_nll": mean_nll, "nll_fp64": total_nll,
            "tokens": tokens, "windows": len(starts)}


# ---------------------------------------------------------------------------
# Model, install, adapters  (load order matters: the quantization assert must
# see the bare trunk *before* the blocks re-wrap the MLPs)
# ---------------------------------------------------------------------------
BYTES_PER_MIB = 2 ** 20


def load_model(args):
    """Same recipe as scripts/train_qwen38_3090.py::load_model — NF4 + bf16
    compute + sdpa on the single GPU, so baseline/dense/full all measure the
    trunk the checkpoint was trained against."""
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"[load] {args.checkpoint} {'bf16' if args.no_4bit else 'nf4'} "
          f"device_map={{'': 0}} bf16 compute sdpa", flush=True)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        quantization_config=None if args.no_4bit else bnb,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    print(f"[load] {time.perf_counter() - t0:.0f}s, weights "
          f"{torch.cuda.memory_allocated(0) / BYTES_PER_MIB:.0f} MiB allocated", flush=True)
    return model


def assert_quantized(model, probe_layer: int) -> str:
    """The trunk must really be 4-bit *before* install re-wraps the MLPs."""
    gate = find_decoder_layers(model)[probe_layer].mlp.gate_proj
    kind = str(type(gate))
    if "Linear4bit" not in kind and "bitsandbytes" not in kind:
        raise RuntimeError(
            f"layer {probe_layer} gate_proj is {kind}, not a bitsandbytes 4-bit linear: "
            "the 27B would need ~54 GiB of VRAM.  Do not run with --no-4bit on a 3090."
        )
    return kind


def install_adapter(model, init_state, manifest: dict):
    """Install + struct-init the blocks, pin them to the trunk device in fp32,
    and freeze everything else — the training script's install path with the
    optimizer removed, so eval measures exactly the module set training wrote.

    ``install_second_order_qwen`` builds block-owned tensors on the CPU (the
    trunk they wrap lives on the GPU); the move is ``recurse=False`` only, so
    the NF4 trunk is never cast (casting ``Params4bit`` would reinterpret its
    uint8 blocks as floats).
    """
    stats = ferd_moe.install_second_order_qwen(
        model,
        init_state=init_state,
        num_experts=manifest["n"],
        rank=manifest["rank"],
    )
    if stats["target_layers"] != list(manifest["layers"]):
        raise ValueError(
            f"installed layers {stats['target_layers']} != manifest layers "
            f"{list(manifest['layers'])} — the init artifact describes a different "
            "layer set than the auto-selected full-attention layers"
        )
    layers = find_decoder_layers(model)
    blocks = [(i, layers[i].mlp) for i in stats["target_layers"]]

    with torch.no_grad():
        for _, block in blocks:
            device = next(block.trunk.parameters()).device
            for param in block.parameters(recurse=False):
                param.data = param.data.to(device=device, dtype=torch.float32)
            for buf in block.buffers(recurse=False):
                if buf is not None:
                    buf.data = buf.data.to(device=device, dtype=torch.float32)

    # Freeze pass identical to training: the forward stays in no_grad either
    # way, and leaving 27B parameters grad-enabled would only risk materializing
    # gradients someone later forgets to free.  (struct_e's requires_grad_(True)
    # is deliberately NOT repeated: eval never builds an optimizer, and
    # requires_grad has no effect on forward numerics.)
    block_param_ids = {id(p) for _, block in blocks for p in block.parameters(recurse=False)}
    frozen = 0
    for param in model.parameters():
        if id(param) not in block_param_ids and param.requires_grad:
            param.requires_grad_(False)
            frozen += 1
    print(f"[install] {len(blocks)} blocks at {stats['target_layers']}, "
          f"{stats['trainable_params']:,} struct-init params, froze {frozen} trunk params",
          flush=True)
    return blocks, stats


def load_adapters(path: Path, blocks, expect: dict) -> dict:
    """Restore the trained block state with ``copy_``; return the artifact manifest.

    The §8 contract in code: the file must contain *exactly* :data:`ADAPTER_KEYS`
    per installed layer — autopoietic buffers (§7 state: ``ema_win``,
    ``rel_mem``, ``diag_win_counts`` …) are refused with an explicit message,
    and any other unexpected/missing name aborts rather than silently dropping
    weights.  Shape and dtype must match the installed fp32 block tensors, so
    the ``copy_`` restores bit-exactly and Task 9-style ``param.copy_`` round
    trips (train save -> eval load) cannot degrade through a hidden cast.
    """
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or "blocks" not in blob or "manifest" not in blob:
        raise ValueError(f"{path}: expected a dict with 'blocks' and 'manifest' "
                         "(written by scripts/train_qwen38_3090.py)")
    saved, meta = blob["blocks"], blob["manifest"]
    want_layers = [layer for layer, _ in blocks]
    bad_keys = sorted(repr(k) for k in saved if type(k) is not int)
    if bad_keys:
        raise ValueError(f"{path}: 'blocks' keys must be int layer ids, got {bad_keys}")
    if sorted(saved) != sorted(want_layers):
        raise ValueError(f"{path}: layers {sorted(saved)} != installed "
                         f"{sorted(want_layers)} — wrong artifact for this checkpoint")

    allowed = set(ADAPTER_KEYS)
    for layer, block in blocks:
        entry = saved[layer]
        names = set(entry)
        leaked = sorted(names & set(AUTOPOIETIC_KEYS))
        if leaked:
            raise ValueError(f"layer {layer}: autopoietic buffers {leaked} present in "
                             f"{path} — §7/§8 forbid these in adapters.pt, refusing to load")
        extra = sorted(names - allowed)
        if extra:
            raise ValueError(f"layer {layer}: unexpected adapter keys {extra} in {path}")
        missing = sorted(allowed - names)
        if missing:
            raise ValueError(f"layer {layer}: adapter tensors missing from {path}: {missing}")
        for name in ADAPTER_KEYS:
            src, dst = entry[name], getattr(block, name)
            if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype:
                raise ValueError(
                    f"layer {layer}.{name}: artifact {tuple(src.shape)}/{src.dtype} != "
                    f"block {tuple(dst.shape)}/{dst.dtype} — refusing a silent cast")
            dst.data.copy_(src)  # dst is on the trunk device; fp32->fp32, bit-exact

    for key, want in (("n_experts", expect["n"]), ("rank", expect["rank"])):
        if int(meta.get(key, -1)) != int(want):
            raise ValueError(f"{path}: manifest {key}={meta.get(key)} != init artifact "
                             f"{want} — adapters were trained for a different block shape")
    if list(meta.get("layers", want_layers)) != list(want_layers):
        print(f"[adapters] WARNING: manifest layers {meta.get('layers')} != installed "
              f"{want_layers}", flush=True)
    if meta.get("checkpoint") and str(meta["checkpoint"]) != str(expect["checkpoint"]):
        print(f"[adapters] WARNING: trained on checkpoint {meta['checkpoint']!r}, "
              f"evaluating {expect['checkpoint']!r}", flush=True)
    if meta.get("seq") and int(meta["seq"]) != int(expect["seq"]):
        print(f"[adapters] NOTE: trained at seq={meta['seq']}, evaluated at seq={expect['seq']} "
              "(fatigue/aging context differs; values stay comparable)", flush=True)
    print(f"[adapters] {path}: step={meta.get('step')} restored bit-exactly "
          f"({len(ADAPTER_KEYS)} tensors x {len(blocks)} layers), autopoietic state zero",
          flush=True)
    return meta


# ---------------------------------------------------------------------------
# Specialization probe + heatmaps
# ---------------------------------------------------------------------------
def _autopoietic_max(blocks) -> float:
    """Largest absolute value anywhere in the §7 buffers (must stay 0 at eval)."""
    worst = 0.0
    for _, block in blocks:
        for name in ("ema_win", "rel_mem", "diag_win_counts"):
            worst = max(worst, float(getattr(block, name).detach().abs().max()))
    return worst


@torch.no_grad()
def run_probe(model, blocks, data: torch.Tensor, starts: list[int], seq: int,
              n_windows: int, seed: int) -> dict:
    """Routing probe for the heatmaps and the stance-cosine gate (full config).

    Runs the first ``n_windows`` wikitext windows **without labels** in eval
    mode — the same mode as every measured pass.  ``last_mask`` is written on
    every forward (block deviation 7), which is exactly what we want to read;
    the autopoietic state must not move, so the §7 buffers are asserted
    all-zero after the probe (belt: the pass also ends with a reset, so any
    future state write during eval can never leak into a later pass).
    """
    prepare_pass(model, seed)
    model.eval()
    sinks: dict[int, list] = {}
    handles = []
    for layer, block in blocks:
        sink = sinks.setdefault(id(block), [])
        handles.append(block.register_forward_hook(
            lambda module, inputs, output, _sink=sink:
            _sink.append(module.last_mask.detach().to("cpu", dtype=torch.float64))))
    try:
        for start in starts[:n_windows]:
            ids, _ = slice_window(data, start, seq)
            model(input_ids=ids)
    finally:
        for h in handles:
            h.remove()

    probe_n = min(n_windows, len(starts))
    util, top_share = {}, {}
    for layer, block in blocks:
        mask = torch.stack(sinks[id(block)]).mean(0)  # [N]: expert wins per token, averaged
        util[layer] = mask
        total = float(mask.sum())
        share = mask / total if total > 0 else mask
        top_share[layer] = float(share.max())
    cos = {layer: float(mean_pairwise_cosine(block.observers.detach().float().flatten(1)))
           for layer, block in blocks}
    rel = {layer: block.rel_mem.detach().to("cpu", dtype=torch.float64).clone()
           for layer, block in blocks}

    dirty = _autopoietic_max(blocks)
    if dirty != 0.0:
        raise RuntimeError(f"probe mutated autopoietic state (max abs {dirty}) — eval-mode "
                           "forwards must not write §7 buffers")
    prepare_pass(model, seed)  # state provably zero again for anything downstream
    return {"util": util, "top_share": top_share, "cosine": cos, "rel_mem": rel,
            "windows": probe_n, "autopoietic_max": dirty}


def _annotate_cells(ax, rows, fmt: str = "%.2f"):
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            ax.text(c, r, fmt % v, ha="center", va="center", fontsize=6,
                    color="white" if v >= 0.66 * max(1e-12, max(max(x) for x in rows)) else "black")


def _grid_heatmap(path: Path, matrices: dict, title: str, note: str,
                  cell_fmt: str = "%.2f", vmin=None, vmax=None) -> None:
    """One PNG: a subplot per matrix (per layer), cells annotated with values."""
    layers = list(matrices)
    n_cols = math.ceil(math.sqrt(len(layers)))
    n_rows = math.ceil(len(layers) / n_cols)
    h_cells, w_cells = matrices[layers[0]].shape
    fig, axes = plt.subplots(
        n_rows, n_cols, squeeze=False,
        figsize=(1.5 + n_cols * max(2.2, 0.45 * w_cells),
                 1.4 + n_rows * max(1.9, 0.32 * h_cells + 0.9)))
    flat = [ax for row in axes for ax in row]
    stacked = torch.stack([matrices[l].flatten() for l in layers])
    lo = float(stacked.min()) if vmin is None else vmin
    hi = float(stacked.max()) if vmax is None else vmax
    if hi <= lo:
        hi = lo + 1.0
    for ax in flat:
        ax.axis("off")
    for ax, layer in zip(flat, layers):
        mat = matrices[layer].numpy()
        ax.axis("on")
        ax.imshow(mat, cmap="viridis", vmin=lo, vmax=hi,
                  interpolation="nearest", aspect="auto")
        _annotate_cells(ax, mat.tolist(), cell_fmt)
        ax.set_title(f"layer {layer}", fontsize=8)
        ax.set_xticks(range(w_cells), [str(i) for i in range(w_cells)], fontsize=5)
        ax.set_yticks(range(h_cells), [str(i) for i in range(h_cells)], fontsize=5) \
            if h_cells > 1 else ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.text(0.01, 0.005, note, fontsize=6.5, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_util_plots(out_dir: Path, probe: dict) -> list[Path]:
    """``util_layer{L}.png`` per layer (N utilization shares) + the combined matrix."""
    rows = {}
    for layer, mask in probe["util"].items():
        total = float(mask.sum())
        share = (mask / total if total > 0 else mask).unsqueeze(0)
        rows[layer] = share
    paths = []
    for layer, share in rows.items():
        p = out_dir / f"util_layer{layer}.png"
        _grid_heatmap(
            p, {layer: share},
            f"layer {layer}: expert utilization share (top-k routing wins / k, "
            f"{probe['windows']} probe windows)",
            "derived from block.last_mask during the eval-mode probe",
            cell_fmt="%.3f")
        paths.append(p)
    matrix = torch.stack([rows[l][0] for l in rows])
    p = out_dir / "util_matrix.png"
    _grid_heatmap(
        p, {f"all({len(rows)} layers)": matrix},
        "expert utilization share, all upcycled layers (rows = layers, cols = experts)",
        "derived from block.last_mask during the eval-mode probe",
        cell_fmt="%.3f")
    paths.append(p)
    return paths


def write_rel_mem_plot(out_dir: Path, probe: dict) -> Path:
    """``rel_mem.png``: the per-layer stance-similarity matrix R as it stands.

    Honest annotation: R is §7 autopoietic state.  Training-time values are
    never saved into ``adapters.pt`` (that is the whole point of the §8
    allowlist) and eval passes reset + refuse to write state, so at eval time
    this matrix is structurally zero.  The plot is still the requested §9
    artifact — it renders whatever R actually holds at probe time (non-zero if
    a future variant ever loads it), and the note states the invariant so the
    zero image is never mistaken for "specialization is uniform".
    """
    return_path = out_dir / "rel_mem.png"
    _grid_heatmap(
        return_path, probe["rel_mem"],
        "stance-similarity R (autopoietic): all zero by construction at eval time",
        "R is §7 state: not in adapters.pt, reset before every pass, eval forwards "
        "cannot write it — the routing picture at eval is util_layer*.png",
        cell_fmt="%.1f")
    return return_path


# ---------------------------------------------------------------------------
# Records, gates, summary
# ---------------------------------------------------------------------------
def _gate(name: str, status: str, value, threshold, detail: str) -> dict:
    return {"name": name, "status": status, "value": value, "threshold": threshold,
            "detail": detail}


def _record_path(out_dir: Path, config: str) -> Path:
    return out_dir / f"ppl_{config}.json"


def _record(out_dir: Path, config: str, args, results: dict, **extra) -> None:
    payload = {"config": config, "seq": int(args.seq), "seed": int(args.seed),
               "checkpoint": str(args.checkpoint),
               "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "datasets": results}
    payload.update(extra)
    path = _record_path(out_dir, config)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    print(f"[record] {path}", flush=True)


def read_ref_ppl(out_dir: Path, ref: str, seq: int, dataset: str,
                 checkpoint: str, trunk_linear: str):
    """PPL of ``ref`` from an earlier run — only if it describes THIS run's model.

    A recorded PPL is comparable across runs only for the same model at the same
    length, so a reference from a different --seq, --checkpoint, or trunk
    quantization (4-bit vs --no-4bit) counts as ABSENT: the gate is skipped
    instead of silently comparing two different models.  Anything unparseable
    or missing recorded fields is likewise treated as absent (skipped), never a
    crash — same policy as an unreadable file.
    """
    path = _record_path(out_dir, ref)
    if not path.exists():
        return None
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
        ppl = blob["datasets"][dataset]["ppl"]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError,
            OSError, UnicodeDecodeError):
        print(f"[gate] WARNING: {path} unreadable or malformed; treating {ref} "
              "reference as absent", flush=True)
        return None
    if (blob.get("seq") != seq or blob.get("checkpoint") != checkpoint
            or blob.get("trunk_linear") != trunk_linear):
        print(f"[gate] WARNING: {path} was recorded at seq={blob.get('seq')!r} "
              f"checkpoint={blob.get('checkpoint')!r} "
              f"trunk_linear={blob.get('trunk_linear')!r}; not comparable to this run — "
              "treating reference as absent", flush=True)
        return None
    return ppl


def build_determinism(first: dict, second: dict) -> dict:
    """Compare the two fp64 ΣNLL sums of the ``full`` config with ``==``."""
    out = {}
    ok = True
    for name in DATASETS:
        a, b = first[name]["nll_fp64"], second[name]["nll_fp64"]
        eq = a == b
        ok = ok and eq
        out[name] = {"nll_first": a, "nll_second": b, "equal": eq}
    out["all_equal"] = ok
    return out


def train_log_gates(path: str) -> list:
    """H_mean / max_share_mean gates over the final 100 logged steps.

    Grad-norm skip steps log neither field (and shorter smoke runs simply have
    fewer rows); both windows are the last ``min(100, available)`` values.
    ``H_mean`` is produced ALREADY normalized by log2 N (diagnostics.
    normalized_entropy: a uniform distribution is exactly 1.0), so the gate is
    the bare fraction 0.85 — multiplying by log2 N here would make it
    permanently unreachable (2.55 for N=8 against a max of 1.0).
    """
    h_vals, m_vals = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn final line of an interrupted run
            if not isinstance(rec, dict):
                continue  # valid JSON but not a step record (e.g. a stray scalar)
            for key, sink in (("H_mean", h_vals), ("max_share_mean", m_vals)):
                v = rec.get(key)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    sink.append(float(v))
    entries = []
    h = h_vals[-TRAIN_LOG_WINDOW:]
    if not h:
        entries.append(_gate("h_mean", "fail", None, H_FRACTION,
                             f"{path}: no finite H_mean values"))
    else:
        hv = sum(h) / len(h)
        entries.append(_gate("h_mean", "pass" if hv >= H_FRACTION else "fail", round(hv, 4),
                             H_FRACTION,
                             f"normalized H (uniform=1.0) >= {H_FRACTION}; "
                             f"mean of last {len(h)} logged steps"))
    m = m_vals[-TRAIN_LOG_WINDOW:]
    if not m:
        entries.append(_gate("max_share", "fail", None, MAX_SHARE_GATE,
                             f"{path}: no finite max_share_mean values"))
    else:
        mv = sum(m) / len(m)
        entries.append(_gate("max_share", "pass" if mv <= MAX_SHARE_GATE else "fail",
                             round(mv, 4), MAX_SHARE_GATE,
                             f"mean of last {len(m)} logged steps"))
    return entries


def stance_cos_gate(cosine: dict) -> dict:
    worst_layer, worst = max(cosine.items(), key=lambda kv: kv[1])
    return _gate("stance_cos", "pass" if worst <= STANCE_COS_GATE else "fail",
                 round(worst, 4), STANCE_COS_GATE,
                 "per-layer mean pairwise observer cosine: "
                 + ", ".join(f"L{layer} {v:.3f}" for layer, v in cosine.items())
                 + f" (worst L{worst_layer})")


def build_gates(args, results: dict, determinism, probe, out_dir: Path,
                quant_kind: str) -> list:
    gates = []
    if determinism is not None:
        gates.append(_gate(
            "determinism", "pass" if determinism["all_equal"] else "fail", None, None,
            "; ".join(f"{n} ΣNLL {'==' if determinism[n]['equal'] else '!='} "
                      f"{determinism[n]['nll_first']:.6f}" for n in DATASETS)))
    full = results.get("full")
    for ds in DATASETS:
        for ref in ("dense", "baseline"):
            name = f"ppl_{ds}_vs_{ref}"
            if full is None:
                gates.append(_gate(name, "skipped", None, PPL_GATE,
                                   "'full' not measured in this run"))
                continue
            if ref in results:
                ref_ppl, src = results[ref][ds]["ppl"], "measured in this run"
            else:
                ref_ppl = read_ref_ppl(out_dir, ref, args.seq, ds,
                                       str(args.checkpoint), quant_kind)
                src = (f"runs/eval/ppl_{ref}.json @ seq={args.seq}" if ref_ppl is not None
                       else f"no comparable seq={args.seq} record for {ref}")
            if ref_ppl is None:
                gates.append(_gate(name, "skipped", None, PPL_GATE, src))
                continue
            delta = round(full[ds]["ppl"] - ref_ppl, 4)  # compare at reported precision:
            gates.append(_gate(                          # ppl floats land on the exact
                name, "pass" if delta <= PPL_GATE else "fail", delta, PPL_GATE,
                f"full {full[ds]['ppl']:.4f} - {ref} {ref_ppl:.4f} ({src})"))
    if args.train_log is None:
        gates.append(_gate("h_mean", "skipped", None, H_FRACTION, "--train-log not given"))
        gates.append(_gate("max_share", "skipped", None, MAX_SHARE_GATE,
                           "--train-log not given"))
    elif not Path(args.train_log).exists():
        # A named-but-absent artifact is a failing gate, never a traceback:
        # `make eval-t3` before/without `make train` must still produce a
        # summary and exit 1 (same policy as every other absent input).
        for name, thr in (("h_mean", H_FRACTION), ("max_share", MAX_SHARE_GATE)):
            gates.append(_gate(name, "fail", None, thr,
                               f"train log not found: {args.train_log}"))
    else:
        try:
            gates.extend(train_log_gates(args.train_log))
        except (OSError, UnicodeDecodeError) as exc:
            for name, thr in (("h_mean", H_FRACTION), ("max_share", MAX_SHARE_GATE)):
                gates.append(_gate(name, "fail", None, thr,
                                   f"train log unreadable: {args.train_log}: {exc}"))
    if probe is not None:
        gates.append(stance_cos_gate(probe["cosine"]))
    else:
        gates.append(_gate("stance_cos", "skipped", None, STANCE_COS_GATE,
                           "probe not run (no 'full' config or --probe-windows 0)"))
    return gates


def write_summary(out_dir: Path, args, configs, results, determinism, probe, gates,
                  manifest, quant_kind: str, adapters_path: Path) -> int:
    failed = [g["name"] for g in gates if g["status"] == "fail"]
    payload = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checkpoint": str(args.checkpoint), "seq": int(args.seq), "seed": int(args.seed),
        "configs": list(configs), "trunk_linear": quant_kind,
        "layers": list(manifest["layers"]), "n_experts": manifest["n"],
        "rank": manifest["rank"],
        "adapters": str(adapters_path) if "full" in configs else None,
        "train_log": args.train_log,
        "ppl": {cfg: {ds: results[cfg][ds]["ppl"] for ds in DATASETS}
                for cfg in configs if cfg in results},
        "determinism": determinism,
        "probe": None if probe is None else {
            "windows": probe["windows"],
            "util_top_share": {str(k): round(v, 4) for k, v in probe["top_share"].items()},
            "stance_cosine": {str(k): round(v, 4) for k, v in probe["cosine"].items()},
        },
        "gates": gates,
        "all_pass": not failed,
    }
    path = out_dir / "summary.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=1), encoding="utf-8")
    tmp.replace(path)

    print(f"[eval] ===================== PPL matrix (seq={args.seq}) "
          f"=====================", flush=True)
    print(f"[eval] {'config':10s}" + "".join(f"{ds:>16s}" for ds in DATASETS), flush=True)
    for cfg in configs:
        if cfg in results:
            print(f"[eval] {cfg:10s}"
                  + "".join(f"{results[cfg][ds]['ppl']:>16.4f}" for ds in DATASETS),
                  flush=True)
    for g in gates:
        value = "" if g["value"] is None else f"{g['value']} "
        print(f"[gate] {g['status'].upper():7s} {g['name']:24s} {value}"
              f"(limit {g['threshold']})  {g['detail']}", flush=True)
    print(f"[eval] {'ALL GATES PASS' if not failed else 'GATES FAILED: ' + ', '.join(failed)}"
          f"  — {path}", flush=True)
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def measure_config(model, streams: dict, args, label: str) -> dict:
    """One config: full wikitext2 test pass + C4-val pass, both under reset."""
    out = {}
    for name, data in streams.items():
        starts = window_starts(data, args.seq, name)
        prepare_pass(model, args.seed)
        res = eval_pass(model, data, starts, args.seq, f"{label}/{name}")
        out[name] = res
        print(f"[eval] {label:9s} {name:10s} ppl={res['ppl']:10.4f}  "
              f"ΣNLL={res['nll_fp64']:.6f}  tokens={res['tokens']:,}  "
              f"windows={res['windows']}", flush=True)
    return out


def _eval_phases(args, configs, model, per_layer, manifest, streams, out_dir: Path,
                 adapters_path: Path, quant_kind: str) -> int:
    """The 4-way state machine: baseline -> install -> dense -> full -> gates."""
    results: dict[str, dict] = {}
    determinism = probe = None
    blocks = None
    if "baseline" in configs:
        results["baseline"] = measure_config(model, streams, args, "baseline")
        _record(out_dir, "baseline", args, results["baseline"], trunk_linear=quant_kind)
    torch.cuda.empty_cache()

    if "dense" in configs or "full" in configs:
        blocks, _stats = install_adapter(model, per_layer, manifest)
        torch.cuda.empty_cache()

    if "dense" in configs:
        set_dense_only(model, True)
        try:
            results["dense"] = measure_config(model, streams, args, "dense")
        finally:
            set_dense_only(model, False)
        _record(out_dir, "dense", args, results["dense"], trunk_linear=quant_kind)
        torch.cuda.empty_cache()

    if "full" in configs:
        ameta = load_adapters(
            adapters_path, blocks,
            {"n": manifest["n"], "rank": manifest["rank"],
             "checkpoint": str(args.checkpoint), "seq": int(args.seq)})
        set_dense_only(model, False)
        first = measure_config(model, streams, args, "full#1")
        second = measure_config(model, streams, args, "full#2")
        determinism = build_determinism(first, second)
        if determinism["all_equal"]:
            print("DETERMINISM PASS", flush=True)
        else:
            for name in DATASETS:
                d = determinism[name]
                if not d["equal"]:
                    print(f"DETERMINISM FAIL {name}: {d['nll_first']!r} != "
                          f"{d['nll_second']!r}", flush=True)
        results["full"] = first
        _record(out_dir, "full", args, first, determinism=determinism,
                adapters=str(adapters_path), adapters_step=ameta.get("step"),
                trunk_linear=quant_kind)
        if args.probe_windows:
            wt_starts = window_starts(streams["wikitext2"], args.seq, "wikitext2 probe")
            probe = run_probe(model, blocks, streams["wikitext2"], wt_starts,
                              args.seq, args.probe_windows, args.seed)
            plots = write_util_plots(out_dir, probe)
            plots.append(write_rel_mem_plot(out_dir, probe))
            print("[probe] heatmaps: " + ", ".join(p.name for p in plots), flush=True)

    gates = build_gates(args, results, determinism, probe, out_dir, quant_kind)
    return write_summary(out_dir, args, configs, results, determinism, probe, gates,
                         manifest, quant_kind, adapters_path)


def _is_oom(exc: BaseException) -> bool:
    return (isinstance(exc, torch.cuda.OutOfMemoryError)
            or "out of memory" in str(exc).lower())


def _retry_argv(seq_fallback: int) -> list:
    """This command line with ``--seq`` replaced by the fallback and retry disabled."""
    argv, skip = [], False
    for token in sys.argv[1:]:
        if skip:
            skip = False
            continue
        if token in ("--seq", "--seq-fallback"):
            skip = True
            continue
        if token.startswith("--seq=") or token.startswith("--seq-fallback="):
            continue
        argv.append(token)
    return [sys.executable, str(Path(__file__).resolve()), *argv,
            "--seq", str(seq_fallback), "--seq-fallback", "0"]


def main(argv=None) -> int:
    args = parse_args(argv)
    configs = validate_configs(args.configs)
    if args.seq < 2:
        _usage_error("[eval] --seq must be >= 2 (at least one prediction target)")
    if args.probe_windows < 0:
        _usage_error("[eval] --probe-windows must be >= 0 (0 skips probe/heatmaps)")
    if args.c4_tokens < args.seq:
        _usage_error(f"[eval] --c4-tokens {args.c4_tokens} < --seq {args.seq}: "
                            "the C4 stream must hold at least one full window")
    if args.checkpoint is None:
        args.checkpoint = default_checkpoint(args)
    adapters_path = Path(args.adapters)
    if "full" in configs and not adapters_path.exists():
        _usage_error(f"[eval] --configs includes 'full' but {adapters_path} does "
                            "not exist — train first (make smoke / make train50) or "
                            "drop 'full' from --configs")
    if args.train_log is not None and not Path(args.train_log).exists():
        _usage_error(f"[eval] --train-log {args.train_log} does not exist")
    init_path = Path(args.init)
    if not init_path.exists() or not init_path.with_suffix(".json").exists():
        _usage_error(f"[eval] init artifact missing: {init_path} (+ .json) — run "
                            "python scripts/svd_init_qwen38.py first")

    # --- validation-only phase (runs on any machine; --help/bad configs exit here) ---
    per_layer, manifest = load_init(init_path)
    print(f"[init] {init_path.name}: layers={manifest['layers']} n={manifest['n']} "
          f"rank={manifest['rank']} init_scale={manifest['init_scale']}", flush=True)
    if not torch.cuda.is_available():
        _usage_error("[eval] CUDA required: this script is the 3090 eval recipe "
                            "(docs/superpowers/plans/2026-11-21-gpu-runbook.md)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"[gpu] {props.name} "
          f"{torch.cuda.mem_get_info(0)[1] / BYTES_PER_MIB:.0f} MiB total "
          f"({torch.cuda.mem_get_info(0)[0] / BYTES_PER_MIB:.0f} MiB free)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    streams = {"wikitext2": build_or_load_wikitext_test(args, tokenizer).to(device),
               "c4": build_or_load_c4_val(args, tokenizer).to(device)}
    model = load_model(args)
    quant_kind = assert_quantized(model, int(manifest["layers"][0]))
    model.eval()

    try:
        rc = _eval_phases(args, configs, model, per_layer, manifest, streams, out_dir,
                          adapters_path, quant_kind)
    except Exception as exc:
        if not _is_oom(exc):
            raise
        print(f"[oom] {type(exc).__name__}: {exc}", flush=True)
        rc = OOM_RETRY_CODE
    if rc == OOM_RETRY_CODE:
        if not 0 < args.seq_fallback < args.seq:
            print(f"[oom] no lower fallback available (--seq-fallback "
                  f"{args.seq_fallback}) — giving up", flush=True)
            return 1
        print(f"[oom] retrying once at seq={args.seq_fallback}", flush=True)
        del model, streams
        gc.collect()
        torch.cuda.empty_cache()
        gc.collect()
        argv = _retry_argv(args.seq_fallback)
        if os.name == "nt":
            return subprocess.call(argv)  # parent must not hold the GPU during retry
        os.execv(argv[0], argv)
    torch.cuda.empty_cache()
    return rc


if __name__ == "__main__":
    sys.exit(main())

