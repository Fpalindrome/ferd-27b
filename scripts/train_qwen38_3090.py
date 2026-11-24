# -*- coding: utf-8 -*-
"""First trainable run of the second-order MoE adapter on Qwen3.8-27B (Task 8).

One RTX 3090, 24 GiB.  The 27B trunk stays frozen in NF4 (``bitsandbytes`` 4-bit,
16.5 GiB of weights measured in the Task 8 preflight) and only the installed
blocks' fp32 tensors train — ``observers`` and the six LoRA factors: 180.4M
parameters, 722 MB in fp32.  The fixed projections ``W_q``/``W_k`` ship as
``requires_grad=False`` parameters and ``struct_e`` is frozen key material (§6),
so all three stay out of the optimizer.  Autopoietic buffers (``ema_win``,
``rel_mem``, ``diag_win_counts`` and the ``*_prev`` shadows) never enter the
optimizer and never enter ``adapters.pt``: they are a *consequence* of the data
order, not parameters, so saving them would pretend a resumed run had seen the
same sequence.  ``ê`` and ``R`` are cross-call state (spec §5.3) and therefore
survive every optimizer step — the run zeroes them once, at start.  Per-pass
resets belong to deterministic eval only (§5.5); the in-loop PPL probe needs
none because a block never ages state while ``self.training`` is False.

Memory: activations are checkpointed through ``ferd_moe.autopoietic.ckpt_context``
so the replay during backward cannot double-count a step's expert wins (§5.3
clock rule), the allocator runs with ``expandable_segments:True``, and the
optimizer is ``bitsandbytes.optim.AdamW8bit`` with two groups (LoRA factors at
``--lr-adapter``, observer/structure tensors at ``--lr-observer``) sharing one
cosine ``LambdaLR`` with a warmup fraction.  Batch is fixed at 1 (there is no ``--bsz``:
one sequence per micro-batch is the only shape the 24 GiB budget and the win-count guard
below are written for), grad-accum 16, seq 1024; an OOM at seq 1024 re-execs the script
once at ``--seq-fallback``.

Diagnostics are guards, not decoration:

* **win-count guard** — every forward adds exactly ``B·T·top_k`` wins across the
  block set (``top_k`` hard picks per token).  The accumulated
  ``diag_win_counts`` delta must match the sum of the ``last_mask_wins`` the
  step's forwards published — both sides exact integer counts, so the guard
  proves the wins were counted **once per optimizer step** despite the checkpoint
  replay.  Any drift here means the §5.3 clock rule is broken, and
  every downstream specialization number would be silently wrong.
* **recompute guard** — ``in_recompute()`` must be False outside backward, and
  the instrumented ``context_fn`` must have fired, else the guard above proves
  nothing.
* **non-zero wins** — after >0 steps the sum of ``diag_win_counts`` must be
  strictly positive, otherwise routing is dead and the run measures nothing.
* **quantization liveness** — the trunk linears must be ``Linear4bit`` before
  install, otherwise 54 GB of bf16 silently went to a 24 GiB card.

Log lines (``runs/train/log.jsonl``, one per training step, identical key set)
carry ``loss``, ``lr``/``lr_observer``, ``grad_norm``, ``win_counts_mean``,
``H_mean``/``H_min``, ``max_share``/``max_share_mean``, ``ema_max``,
``R_spec_mean``, ``cos_mean``, ``wins``, ``peak_MiB``/``reserved_MiB``,
``tok_per_s`` and, once a PPL probe has run, ``loss_moe``/``ppl`` next to the
trunk-only ``loss_dense``/``ppl_dense`` measured on the same held-out windows.
Config and PPL probes go to ``config.json`` / ``eval.jsonl`` so ``log.jsonl``
stays one line per step.

Usage (repo root; smoke first, full run only with the user's go-ahead)::

    python scripts/train_qwen38_3090.py --steps 5             # smoke
    python scripts/train_qwen38_3090.py                       # 500 steps
    python scripts/train_qwen38_3090.py --resume              # continue adapters.pt

``--init`` must be the artifact Task 6 wrote (``runs/init/init_N8_r16.safetensors``)
so the two runs are comparable; its manifest also pins the target layers and the
checkpoint they were computed from, and both are asserted, not assumed.
"""
from __future__ import annotations

import os

# Must precede the torch import: the allocator reads this at first CUDA use, and
# the 27B trunk + fp32 adapter blocks + checkpointed activations fragment a
# default-segment allocator into an OOM at seq 1024.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import bitsandbytes  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from bitsandbytes.optim import AdamW8bit  # noqa: E402
from datasets import load_dataset  # noqa: E402
from torch.optim.lr_scheduler import LambdaLR  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

import ferd_moe  # noqa: E402
from ferd_moe.autopoietic import ckpt_context, in_recompute  # noqa: E402
from ferd_moe.diagnostics import mean_pairwise_cosine, per_layer_metrics  # noqa: E402
from ferd_moe.install import find_decoder_layers  # noqa: E402
from ferd_moe.svd_init import load_init  # noqa: E402

BITSANDBYTES_VERSION = bitsandbytes.__version__
TRANSFORMERS_VERSION = transformers.__version__

REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = "Qwen/Qwen3.8-27B"
DEFAULT_INIT = REPO_DIR / "runs" / "init" / "init_N8_r16.safetensors"
DEFAULT_OUT = REPO_DIR / "runs" / "train"
DEFAULT_DATA_CACHE = REPO_DIR / "runs" / "data" / "wikitext2_train_1024.pt"

# Block-owned tensors the run owns.  ``struct_e`` is in the list although it is
# registered as a *buffer* (Task 5): it is SVD-derived key material (§6), so it
# must round-trip through ``adapters.pt`` — but it stays frozen (final review
# F3) and is never handed to the optimizer.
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
# Optimizer groups per the task brief: the LoRA factors ride the adapter LR, the
# observer bank / routing projections / structure memory ride the observer LR.
LORA_KEYS = ("lora_A_gate", "lora_B_gate", "lora_A_up", "lora_B_up",
             "lora_A_down", "lora_B_down")
OBSERVER_KEYS = ("observers", "W_q", "W_k", "struct_e")
# §7: never optimized, never saved.  Listed explicitly so a future buffer that
# *should* be trained has to be added above deliberately.
AUTOPOIETIC_KEYS = ("ema_win", "rel_mem", "diag_win_counts", "ema_win_prev",
                    "rel_mem_prev", "last_mask")

BYTES_PER_MIB = 2 ** 20

# Recompute accounting, bumped by the instrumented ``context_fn`` below.
RECOMPUTES = {"n": 0}


class _CountingContext:
    """Wraps one half of ``ckpt_context()`` to count backward replays."""

    __slots__ = ("_inner",)

    def __init__(self, inner) -> None:
        self._inner = inner

    def __enter__(self):
        RECOMPUTES["n"] += 1
        return self._inner.__enter__()

    def __exit__(self, *exc):
        return self._inner.__exit__(*exc)


def counted_ckpt_context():
    """``context_fn`` for activation checkpointing that also counts replays.

    The forward half is ``ckpt_context``'s no-op; only the recompute half is
    wrapped, so ``RECOMPUTES['n'] > 0`` after a backward proves both that the
    context is actually wired into the checkpointed regions and that the
    non-reentrant replay happened.
    """
    forward, recompute = ckpt_context()
    return forward, _CountingContext(recompute)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Train the second-order MoE adapter on Qwen3.8-27B on one RTX 3090."
    )
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                    help="Hub repo id or local snapshot dir (default: %(default)s)")
    ap.add_argument("--init", default=str(DEFAULT_INIT),
                    help="SVD init artifact from scripts/svd_init_qwen38.py (Task 6)")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="output dir for adapters.pt + log.jsonl (default: %(default)s)")
    ap.add_argument("--data-cache", default=str(DEFAULT_DATA_CACHE),
                    help="tokenized WikiText-2 train cache (built on first run)")
    ap.add_argument("--dataset", default="Salesforce/wikitext",
                    help="WikiText-2 repo id ('wikitext' alone is not loadable with "
                         "datasets>=5, which needs namespace/name)")
    ap.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    ap.add_argument("--c4-mix-tokens", type=int, default=2_500_000,
                    help="tokens streamed from allenai/c4 en TRAIN interleaved 50/50 with "
                         "the WikiText-2 train docs (0 = wiki only).  The validation split "
                         "is never read: it is the held-out eval corpus.  When at default, "
                         "the data cache becomes runs/data/wikitext2_c4_train_1024.pt.")
    ap.add_argument("--observer-ortho", type=float, default=0.01,
                    help="weight of an observer-only pairwise-cosine^2 penalty added to "
                         "the loss; keeps the observer projections (and hence the derived "
                         "stance directions) distinct across deep layers.  NOT a router "
                         "load-balancing loss: 0 disables.")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seq", type=int, default=1024, help="context length")
    ap.add_argument("--seq-fallback", dest="seq_fallback", type=int, default=512,
                    help="context length to retry once with if seq 1024 OOMs "
                         "(0 disables the retry)")
    ap.add_argument("--accum", type=int, default=16, help="gradient accumulation micro-batches")
    ap.add_argument("--lr-adapter", dest="lr_adapter", type=float, default=1e-4,
                    help="LR for the LoRA factors")
    ap.add_argument("--lr-observer", dest="lr_observer", type=float, default=5e-4,
                    help="LR for the observer bank (W_q / W_k / struct_e stay frozen, §6)")
    ap.add_argument("--warmup", type=float, default=0.03,
                    help="linear LR warmup as a fraction of --steps")
    ap.add_argument("--max-grad-norm", dest="max_grad_norm", type=float, default=1.0)
    ap.add_argument("--adam-beta2", dest="adam_beta2", type=float, default=0.99)
    ap.add_argument("--save-every", dest="save_every", type=int, default=100)
    ap.add_argument("--eval-every", dest="eval_every", type=int, default=100,
                    help="steps between PPL probes (dense baseline + MoE, same windows)")
    ap.add_argument("--eval-windows", dest="eval_windows", type=int, default=8,
                    help="held-out windows per PPL probe")
    ap.add_argument("--log-every", dest="log_every", type=int, default=1)
    ap.add_argument("--diag-every", dest="diag_every", type=int, default=10,
                    help="steps between per-expert win-share histograms")
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--resume", action="store_true",
                    help="continue from adapters.pt (trainable state only; autopoietic "
                         "buffers are re-entered from zero by design, see module docstring)")
    ap.add_argument("--skip-ppl", action="store_true",
                    help="skip the dense/MoE PPL probes (smoke on a cold cache)")
    ap.add_argument("--no-4bit", action="store_true",
                    help="load the trunk in bf16 instead of NF4 (needs >24 GiB; dev only)")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _tokenizer_identity(tokenizer) -> str:
    """Cache identity for a tokenizer: ``name_or_path`` plus vocabulary size.

    Token ids are only meaningful for the tokenizer that produced them.  Without this
    key, pointing ``--checkpoint`` at a second model would silently retrain on token ids
    from the first one's vocabulary — wrong data, no error.
    """
    name = getattr(tokenizer, "name_or_path", None) or type(tokenizer).__name__
    vocab = getattr(tokenizer, "vocab_size", None)
    if vocab is None:
        vocab = len(tokenizer)
    return f"{name}|vocab={int(vocab)}"


def _stream_c4_train(tokenizer, max_tokens: int) -> list:
    """C4 en TRAIN documents until ``max_tokens`` tokens, streamed (never downloaded whole).

    ``train`` split only, and that is a leak-safety invariant, not a preference: the
    eval gate scores on the C4 *validation* split (``runs/data/c4_en_val_65536.pt``),
    so validation text entering training would report a trained-on split as held-out.
    Per-document token counts drive the stop condition; ~2.5M tokens is one pass of
    the streaming iterator (tens of minutes at hub speed) paid once per cache build.
    """
    ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
    docs, total, next_report = [], 0, 250_000
    for ex in ds:
        text = ex["text"] or ""
        if not text.strip():
            continue
        docs.append(text)
        total += len(tokenizer(text)["input_ids"])
        if total >= next_report:
            print(f"[data] c4 train mix: {total:,}/{max_tokens:,} tokens", flush=True)
            next_report += 250_000
        if total >= max_tokens:
            break
    print(f"[data] c4 train mix done: {len(docs):,} docs, {total:,} tokens", flush=True)
    return docs


def build_or_load_data(args: argparse.Namespace, tokenizer) -> torch.Tensor:
    """Tokenized WikiText-2 (optionally 50/50-mixed with C4 en train) as one
    ``[1, n]`` int64 tensor.

    With ``--c4-mix-tokens > 0`` the corpus is WikiText-2 train docs interleaved
    50/50 with streamed C4 en TRAIN docs (see :func:`_stream_c4_train`); at the
    default ``--data-cache`` the result lands in ``wikitext2_c4_train_1024.pt`` so
    the pure-WikiText-2 cache stays valid, and ``c4_mix_tokens`` joins the cache
    identity so a size change rebuilds instead of silently serving stale mixing.
    Cached as a single ``.pt`` so re-runs never touch the network.  A hit is validated
    against this run: shape/``n_tokens``, enough tokens for the eval windows, and the
    ``checkpoint`` + :func:`_tokenizer_identity` provenance recorded at build time — a
    cache built by another tokenizer is reported and rebuilt, never served.  The payload
    is the packed token stream (documents joined with a blank line, then
    concatenated), so one cache serves any ``--seq``: windows are cut at
    runtime by :func:`window_batches`, which is what makes ``--seq-fallback``
    cheap.  The last ``--eval-windows`` non-overlapping windows are held out and
    never trained on.
    """
    mixed = int(args.c4_mix_tokens) > 0
    # A mixed corpus is a different dataset: at the default --data-cache the name
    # gains _c4 so the pure WikiText-2 cache stays valid (and vice versa).  An
    # explicit --data-cache is honoured verbatim; the c4_mix_tokens identity key
    # below then catches pure-vs-mixed (or mix-size) mismatches on it.
    cache = (DEFAULT_DATA_CACHE.with_name("wikitext2_c4_train_1024.pt")
             if mixed and str(args.data_cache) == str(DEFAULT_DATA_CACHE)
             else Path(args.data_cache))
    token_id = _tokenizer_identity(tokenizer)
    want = {"checkpoint": str(args.checkpoint), "tokenizer_id": token_id}
    if mixed:
        want["c4_mix_tokens"] = str(args.c4_mix_tokens)
    if cache.exists():
        blob = torch.load(cache, map_location="cpu", weights_only=True)
        ids = blob["input_ids"]
        if ids.dim() != 2 or ids.shape[0] != 1 or int(blob["n_tokens"]) != int(ids.numel()):
            raise ValueError(f"corrupt data cache {cache}: shape {tuple(ids.shape)} "
                             f"vs n_tokens {blob.get('n_tokens')}")
        if int(ids.numel()) < (args.eval_windows + 1) * args.seq:
            raise ValueError(f"data cache {cache} has {ids.numel():,} tokens, too few for "
                             f"{args.eval_windows} eval windows of {args.seq}; rebuild it")
        stale = [f"{key}: cache built for {str(blob.get(key, '<missing>'))!r}, "
                 f"this run wants {want[key]!r}" for key in sorted(want)
                 if str(blob.get(key, "")) != want[key]]
        if stale:
            print("[data] cache stale, rebuilding: " + "; ".join(stale), flush=True)
        else:
            print(f"[data] cache hit {cache}: {ids.numel():,} tokens, {token_id}", flush=True)
            return ids

    print(f"[data] building {cache} from {args.dataset}:{args.dataset_config}"
          + (f" + allenai/c4:en:train ({args.c4_mix_tokens:,} tokens)" if mixed else "")
          + " (network)", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset, args.dataset_config, split="train")
    wt_docs = [ex["text"] for ex in ds if ex["text"].strip()]
    if mixed:
        c4_docs = _stream_c4_train(tokenizer, int(args.c4_mix_tokens))
        n = min(len(wt_docs), len(c4_docs))
        docs = [d for pair in zip(wt_docs[:n], c4_docs[:n]) for d in pair]
        docs.extend(wt_docs[n:])
        docs.extend(c4_docs[n:])
    else:
        docs = wt_docs
    text = "\n\n".join(docs)
    input_ids = torch.tensor(tokenizer(text)["input_ids"], dtype=torch.long).view(1, -1)
    if input_ids.numel() < (args.eval_windows + 1) * args.seq:
        raise ValueError(f"tokenized corpus is {input_ids.numel():,} tokens, too few for "
                         f"{args.eval_windows} eval windows of {args.seq}")
    tmp = cache.with_name(cache.name + ".tmp")
    torch.save({"input_ids": input_ids, "n_tokens": int(input_ids.numel()),
                "dataset": (f"{args.dataset}:{args.dataset_config}"
                            + (f"+allenai/c4:en:train={int(args.c4_mix_tokens)}"
                               if mixed else "")),
                "c4_mix_tokens": int(args.c4_mix_tokens),
                "checkpoint": want["checkpoint"], "tokenizer_id": token_id}, tmp)
    tmp.replace(cache)
    print(f"[data] wrote {cache}: {input_ids.numel():,} tokens, {token_id}", flush=True)
    return input_ids


def window_batches(data: torch.Tensor, seq: int, eval_windows: int, seed: int):
    """(train window starts, held-out eval window starts), non-overlapping.

    ``seq`` tokens per window become ``seq-1`` prediction targets: the last token
    of a window has no label, so a forward gets ``input_ids = w[:-1]`` and
    ``labels = w[1:]``.
    """
    n_windows = int(data.shape[1]) // seq
    if n_windows <= eval_windows:
        raise ValueError(f"only {n_windows} windows of {seq} tokens; need > {eval_windows}")
    eval_starts = [(n_windows - 1 - i) * seq for i in range(eval_windows)]
    train_starts = [i * seq for i in range(n_windows - eval_windows)]
    random.Random(seed).shuffle(train_starts)
    print(f"[data] {n_windows} windows of {seq}: {len(train_starts)} train, "
          f"{len(eval_starts)} held-out", flush=True)
    return train_starts, eval_starts


def slice_batch(data: torch.Tensor, start: int, seq: int, device):
    window = data[0, start:start + seq].to(device).unsqueeze(0)
    return window, window


# ---------------------------------------------------------------------------
# Adapter save / load
# ---------------------------------------------------------------------------
def adapter_state(blocks) -> dict:
    """Trainable block state on CPU, as ``{layer_index: {name: Tensor}}``.

    Deliberately whitelist-only (:data:`ADAPTER_KEYS`): a ``state_dict()`` would
    drag the NF4 trunk in, and even the block-local ``state_dict()`` would add
    the autopoietic buffers that §7 keeps out of the artifact.
    """
    return {layer: {name: getattr(block, name).detach().cpu() for name in ADAPTER_KEYS}
            for layer, block in blocks}


def _plain(value):
    """JSON-safe manifest values.

    ``torch.__version__`` is a ``TorchVersion`` object and the block kwargs can
    carry odd scalars; ``load_adapters`` reads the artifact with
    ``weights_only=True``, which refuses any class it has not been told to trust.
    Flattening the manifest to primitives at save time keeps ``--resume`` working.
    """
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return str(value)


def save_adapters(path: Path, blocks, step: int, args: argparse.Namespace,
                  manifest: dict, stats: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest_out = {
        "step": step,
        "layers": [layer for layer, _ in blocks],
        "n_experts": manifest["n"],
        "rank": manifest["rank"],
        "init": str(args.init),
        "checkpoint": str(args.checkpoint),
        "target_layers_source": "init manifest, asserted at install",
        "block_kwargs": stats["block_kwargs"],
        "seed": args.seed,
        "lr_adapter": args.lr_adapter,
        "lr_observer": args.lr_observer,
        "warmup": args.warmup,
        "steps": args.steps,
        "seq": args.seq,
        "accum": args.accum,
        "torch": torch.__version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"manifest": _plain(manifest_out), "blocks": adapter_state(blocks)}, tmp)
    tmp.replace(path)
    print(f"[save] {path} step={step} {path.stat().st_size / BYTES_PER_MIB:.1f} MiB", flush=True)


def load_adapters(path: Path, blocks) -> int:
    """Restore trainable state only; returns the step the artifact stopped at."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    saved = blob["blocks"]
    want = adapter_state(blocks)
    if set(saved) != set(want):
        raise ValueError(f"adapters layers {sorted(saved)} != installed {sorted(want)}")
    for layer, block in blocks:
        got, keys = set(saved[layer]), set(want[layer])
        if got != keys:
            raise ValueError(f"layer {layer} adapter key mismatch: "
                             f"missing={sorted(keys - got)[:6]} unexpected={sorted(got - keys)[:6]}")
        # strict=False only to skip trunk.* (quantized, never saved) and the
        # autopoietic buffers; a missing adapter tensor or an unexpected key
        # would mean silently dropped weights.
        missing, unexpected = block.load_state_dict(saved[layer], strict=False)
        if unexpected:
            raise ValueError(f"layer {layer}: unexpected adapter keys {unexpected}")
        leaked = [k for k in missing if k.split(".")[0] != "trunk" and k not in AUTOPOIETIC_KEYS]
        if leaked:
            raise ValueError(f"layer {layer}: adapter tensors missing from artifact: {leaked}")
    meta = blob["manifest"]
    print(f"[resume] {path}: step={meta['step']} lr_adapter={meta['lr_adapter']} "
          f"lr_observer={meta['lr_observer']} autopoietic buffers re-entered from zero",
          flush=True)
    return int(meta["step"])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def load_model(args: argparse.Namespace):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"[load] {args.checkpoint} nf4 device_map={{'': 0}} bf16 compute sdpa", flush=True)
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


def install_adapter(model, init_state, manifest, lr_adapter: float, lr_observer: float):
    """Install blocks, pin them to the trunk's device in fp32, and freeze the rest.

    ``install_second_order_qwen`` builds the block-owned tensors on the CPU
    (the trunk it wraps lives on the GPU), so they are moved here — a block left
    on the host would either crash the first einsum or, worse, train parameters
    nobody reads.  The move is restricted to ``recurse=False`` tensors so the NF4
    trunk is never cast: casting ``Params4bit`` would reinterpret its uint8
    blocks as floats.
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

    # §7 freeze list, globally: install only scopes its pass to the blocks, and
    # quantized loading leaves norms / embeddings / lm_head with grad enabled.
    block_param_ids = {id(p) for _, block in blocks for p in block.parameters(recurse=False)}
    frozen = 0
    for param in model.parameters():
        if id(param) not in block_param_ids and param.requires_grad:
            param.requires_grad_(False)
            frozen += 1

    # ``struct_e`` stays out of the trainable set (final review F3): §6 pins it as
    # frozen key material and §11 has no deviation that trains it.  It is still a
    # buffer rather than a Parameter, so it round-trips through ``adapters.pt``
    # and ``load_adapters`` restores it — it just never receives a gradient.
    train = [p for p in model.parameters() if p.requires_grad]
    n_param = sum(p.numel() for p in train)
    expected = stats["trainable_params"]
    if n_param != expected:
        raise AssertionError(f"trainable numel {n_param} != expected {expected}")

    # W_q (and W_k, if the block makes it fixed) are Parameters with
    # requires_grad=False — §5 deviation 6 keeps the random projections frozen —
    # so the groups are built from the tensors that actually want a gradient, and
    # the coverage assert below compares against `train`, not against the name
    # list.  Names stay listed so a future decision to train W_q takes effect
    # here without touching the key tuples.
    def _named(keys):
        out = []
        for _, block in blocks:
            for name in keys:
                tensor = getattr(block, name)
                if tensor.requires_grad:
                    out.append(tensor)
        return out

    groups = [
        {"params": _named(LORA_KEYS), "lr": lr_adapter, "name": "adapter"},
        {"params": _named(OBSERVER_KEYS), "lr": lr_observer, "name": "observer"},
    ]
    if {id(p) for g in groups for p in g["params"]} != {id(p) for p in train}:
        raise AssertionError(
            "optimizer groups do not cover exactly the trainable tensors: "
            f"groups={sum(len(g['params']) for g in groups)} trainable={len(train)}"
        )
    if any(g["name"] == "observer" and not g["params"] for g in groups):
        raise AssertionError("no trainable observer/structure tensors found")
    if frozen:
        print(f"[install] froze {frozen} non-adapter parameters", flush=True)
    print(f"[install] {len(blocks)} blocks at {stats['target_layers']}, "
          f"{n_param:,} trainable fp32 = {n_param * 4 / 1e6:.1f} MB, "
          f"grad-enabled={sum(p.requires_grad for p in train)}/{len(train)}", flush=True)
    return blocks, groups, train, stats


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def log_line(run_dir: Path, name: str, record: dict) -> None:
    """Append one JSON line to ``run_dir/name`` and echo it to stdout."""
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    with open(run_dir / name, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def diagnostics(blocks) -> dict:
    """Aggregate Task 7's metrics over the installed blocks.

    ``win_counts_mean`` is the per-expert mean win count across layers (the
    specialization picture in one vector); ``ema_max`` is the most fatigued
    expert anywhere; ``cos_mean`` is the mean pairwise cosine between the N
    observer banks of a layer (flattened to one row per expert): near 0 means
    the observers stayed orthogonal, positive drift means experts are converging
    on the same stance.
    """
    rows = [per_layer_metrics(block) for _, block in blocks]
    n = len(rows)
    counts = torch.stack([r["win_counts"] for r in rows]).mean(0)
    return {
        "win_counts_mean": [round(v, 2) for v in counts.tolist()],
        "H_mean": round(sum(r["H"] for r in rows) / n, 4),
        "H_min": round(min(r["H"] for r in rows), 4),
        "max_share": round(max(r["max_share"] for r in rows), 4),
        "max_share_mean": round(sum(r["max_share"] for r in rows) / n, 4),
        "ema_max": round(max(float(r["ema_win"].max()) for r in rows), 4),
        "R_spec_mean": round(sum(r["rel_mem_spec"] for r in rows) / n, 4),
        "cos_mean": round(sum(mean_pairwise_cosine(block.observers.detach().flatten(1))
                              for _, block in blocks) / n, 4),
        "diag_sum": round(sum(float(r["win_counts"].sum()) for r in rows), 1),
    }


def histogram(run_dir: Path, step: int, blocks) -> None:
    """Per-expert win share per layer — the specialization picture Task 9 judges."""
    rows = {}
    for layer, block in blocks:
        counts = per_layer_metrics(block)["win_counts"]
        share = counts / counts.sum().clamp_min(1.0)
        rows[str(layer)] = [round(v, 4) for v in share.tolist()]
    with open(run_dir / "diag_hist.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": step, "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                             "win_share": rows}) + "\n")


# ---------------------------------------------------------------------------
# Eval / PPL
# ---------------------------------------------------------------------------
@torch.no_grad()
def mean_loss(model, data, starts, seq, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for start in starts:
        ids, labels = slice_batch(data, start, seq, device)
        loss = model(input_ids=ids, labels=labels).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite eval loss at window {start}: {float(loss)}")
        total += float(loss)
        n += 1
    model.train()
    return total / n


def _ppl(loss: float) -> float:
    """Perplexity, clamped so a diverging run reports e^30 rather than crashing the log."""
    return math.exp(min(loss, 30.0))


def ppl_pair(model, blocks, data, starts, seq, device) -> dict:
    """Trunk-only vs MoE loss on the same held-out windows.

    ``set_dense_only(True)`` makes every block return ``trunk(x)`` exactly, so the
    two numbers differ only by the adapter — the comparison the spec's acceptance
    criterion is written against.  The probe runs in eval mode: a block only ages
    ``diag_win_counts`` / the EMA state while ``self.training``, so evaluating the
    held-out windows in train mode would fold eval tokens into the *training*
    routing diagnostics that ``log.jsonl`` reports.
    """
    was_training = model.training
    model.eval()
    try:
        ferd_moe.set_dense_only(model, True)
        dense = mean_loss(model, data, starts, seq, device)
        ferd_moe.set_dense_only(model, False)
        moe = mean_loss(model, data, starts, seq, device)
    finally:
        ferd_moe.set_dense_only(model, False)
        if was_training:
            model.train()
    return {"loss_dense": round(dense, 4), "ppl_dense": round(_ppl(dense), 2),
            "loss_moe": round(moe, 4), "ppl": round(_ppl(moe), 2)}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def lr_scale(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup to the group LR, then cosine decay to zero."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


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
    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    adapters_path = run_dir / "adapters.pt"

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    init_path = Path(args.init)
    if not init_path.exists() or not init_path.with_suffix(".json").exists():
        raise SystemExit(f"init artifact missing: {init_path} (+ .json). Run "
                         "scripts/svd_init_qwen38.py first (Task 6).")
    per_layer, manifest = load_init(init_path)
    print(f"[init] {init_path.name}: layers={manifest['layers']} n={manifest['n']} "
          f"rank={manifest['rank']} init_scale={manifest['init_scale']}", flush=True)
    if str(args.checkpoint) != str(manifest["model"]):
        print(f"[init] WARNING: --checkpoint {args.checkpoint} != artifact model "
              f"{manifest['model']}", flush=True)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required: this script is the 3090 training recipe")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"[gpu] {props.name} {props.total_memory / BYTES_PER_MIB:.0f} MiB "
          f"(free {free_b / BYTES_PER_MIB:.0f} MiB), torch {torch.__version__}", flush=True)
    if not args.no_4bit and free_b < 21 * 1024 * BYTES_PER_MIB:  # 21 GiB
        print("[gpu] WARNING: under 21 GiB free — the NF4 trunk alone needs ~16.5 GiB; "
              "close whatever else is on the GPU before this can fit", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    data = build_or_load_data(args, tokenizer)

    model = load_model(args)
    quant_kind = assert_quantized(model, int(manifest["layers"][0]))
    print(f"[model] {type(model).__name__} trunk linear = {quant_kind}", flush=True)
    text_config = getattr(model.config, "text_config", model.config)
    print(f"[model] layers={text_config.num_hidden_layers} hidden={text_config.hidden_size} "
          f"vocab={text_config.vocab_size}", flush=True)

    blocks, groups, train, stats = install_adapter(model, per_layer, manifest,
                                             args.lr_adapter, args.lr_observer)
    top_k = blocks[0][1].top_k

    # Checkpointing: the adapter's einsums are cheap, the trunk's activations are
    # not; ckpt_context keeps the §5.3 clock rule true through the replay, and the
    # instrumented wrapper lets the recompute guard below prove it happened.
    # Inputs must require grad for the checkpointed region to get a graph at all,
    # since every embedding weight is frozen.
    model.enable_input_require_grads()
    model.activation_checkpointing_enable(
        {"context_fn": counted_ckpt_context, "use_reentrant": False}
    )

    start_step = 0
    if args.resume:
        if not adapters_path.exists():
            raise SystemExit(f"--resume but {adapters_path} does not exist")
        start_step = load_adapters(adapters_path, blocks)
    elif adapters_path.exists():
        print(f"[warn] {adapters_path} exists; overwriting at the first save "
              "(use --resume to continue from it)", flush=True)

    optimizer = AdamW8bit(groups, betas=(0.9, args.adam_beta2), eps=1e-8, weight_decay=0.01)
    warmup_steps = int(round(args.warmup * args.steps))
    # torch refuses last_epoch >= 0 unless every group remembers its initial_lr
    # (normally recorded by the fresh scheduler construction).  With it set, the
    # scheduler's initial step lands on last_epoch == start_step, so the resumed
    # run continues the cosine curve at exactly the value the fresh run used.
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    scheduler = LambdaLR(optimizer, lambda s: lr_scale(s, warmup_steps, args.steps),
                         last_epoch=start_step - 1)
    # §5.3: ê / R are cross-call persistent state, so this is the run's *only*
    # reset — the point where the run's own history starts (deviation: a resumed
    # run still starts its prior history here, matching the fresh-run semantics
    # the adapters.pt contract establishes for the autopoietic buffers).
    model.set_autopoietic_reset()

    train_starts, eval_starts = window_batches(data, args.seq, args.eval_windows, args.seed)
    model.train()

    log_line(run_dir, "config.json", {
        "event": "config", "checkpoint": str(args.checkpoint), "init": str(args.init),
        "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_DIR,
                              capture_output=True, text=True).stdout.strip(),
        "gpu": props.name, "gpu_MiB": round(props.total_memory / BYTES_PER_MIB),
        "gpu_free_MiB": round(free_b / BYTES_PER_MIB), "trunk_linear": quant_kind,
        "torch": torch.__version__, "transformers": TRANSFORMERS_VERSION,
        "bitsandbytes": BITSANDBYTES_VERSION,
        "seed": args.seed, "steps": args.steps, "start_step": start_step,
        "lr_adapter": args.lr_adapter, "lr_observer": args.lr_observer,
        "warmup_steps": warmup_steps, "accum": args.accum, "seq": args.seq,
        "layers": stats["target_layers"], "n_experts": manifest["n"], "top_k": top_k,
        "rank": manifest["rank"], "block_kwargs": stats["block_kwargs"],
        # §5.3 ages ê / R once per *forward* and an optimizer step is ``accum``
        # forwards, so the decay one update actually sees is the composition.
        "beta": blocks[0][1].beta,
        "beta_eff_per_opt_step": round(blocks[0][1].beta ** args.accum, 6),
        "trainable_params": sum(p.numel() for p in train),
        "trainable_MB": round(sum(p.numel() for p in train) * 4 / 1e6, 1),
        "eval_windows": len(eval_starts), "train_windows": len(train_starts),
        "peak_MiB": round(torch.cuda.max_memory_allocated(0) / BYTES_PER_MIB, 1),
    })

    exit_code = _train_loop(args, run_dir, adapters_path, model, blocks, train, optimizer,
                            scheduler, data, train_starts, eval_starts, device, start_step,
                            top_k, manifest, stats)
    if exit_code != 1 or not args.seq_fallback or args.seq_fallback >= args.seq:
        torch.cuda.empty_cache()  # phase end (brief step 9)
        return exit_code
    # Re-exec at the fallback length.  execv (not subprocess) so this process'
    # ~20 GiB CUDA context is gone before the child loads the trunk again.
    argv = _retry_argv(args.seq_fallback)
    print(f"[oom] retrying once at seq={args.seq_fallback}: {' '.join(argv[1:])}", flush=True)
    del model, optimizer, train, scheduler, data
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    if os.name == "nt":
        # os.execv on Windows is a spawn: the parent exits without waiting, so the
        # child's exit code never reaches the caller.  Wait for it instead and
        # hand back the retry's real status.
        return subprocess.call(argv)
    os.execv(argv[0], argv)


def _observer_ortho_penalty(blocks) -> torch.Tensor:
    """Mean over blocks of mean off-diagonal observer Gram^2 — differentiable.

    Same math as :func:`ferd_moe.diagnostics.mean_pairwise_cosine` (L2-normalized
    rows, off-diagonal mean), but that helper ``detach``es to a float on purpose —
    it is a diagnostic.  A penalty needs gradients, so this mirror lives here
    instead of weakening the metric.  It touches only ``block.observers``: an
    observer-only regularizer keeping the projections (hence derived stances)
    distinct in deep layers, NOT router load-balancing.  Computed per micro-batch
    because each ``loss.backward()`` frees its own copy of this small graph.
    """
    terms = []
    for _, block in blocks:
        st = block.observers.flatten(1)
        n = st.shape[0]
        if n < 2:
            terms.append(st.new_zeros(()))
            continue
        unit = st / st.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        gram = unit @ unit.T
        terms.append(((gram.sum() - gram.diagonal().sum()) / (n * (n - 1))).pow(2))
    return sum(terms) / len(terms)


def _train_loop(args, run_dir, adapters_path, model, blocks, train, optimizer, scheduler,
                data, train_starts, eval_starts, device, start_step, top_k, manifest, stats) -> int:
    n_micro = args.accum
    # Batch is fixed at 1 (slice_batch emits a single sequence): the 24 GiB budget and
    # the win-count guard below are both written against that shape.
    tokens_per_step = (args.seq - 1) * args.accum
    stream = list(train_starts)
    cursor = 0
    dense_metrics: dict = {}
    loss_total, t_prev = 0.0, time.perf_counter()
    steps_done = 0
    optimizer.zero_grad(set_to_none=True)

    try:
        for step in range(start_step, args.steps):
            if in_recompute():
                raise AssertionError("in_recompute() true outside backward before the step")
            step_loss, exp_wins = 0.0, 0.0
            before = sum(float(b.diag_win_counts.sum()) for _, b in blocks)

            for _ in range(n_micro):
                if cursor >= len(stream):
                    random.Random(args.seed + step).shuffle(stream)
                    cursor = 0
                ids, labels = slice_batch(data, stream[cursor], args.seq, device)
                cursor += 1
                out = model(input_ids=ids, labels=labels)
                loss = out.loss / n_micro
                if args.observer_ortho:
                    loss = loss + args.observer_ortho * _observer_ortho_penalty(blocks) / n_micro
                loss_value = float(out.loss.detach())
                loss.backward()
                # Drop the 0.5 GiB logits tensor now: the next micro-batch would
                # otherwise allocate its own while this one is still referenced.
                del out, loss, ids, labels
                step_loss += loss_value
                # Both sides of the guard are now exact integer counts.  Each
                # forward writes the per-expert winner count of *that* forward —
                # `last_mask_wins`, `mask.sum(dim=(0, 1))`, a whole-valued fp32
                # tensor (batch is 1, so no reduction lands near 2**24) — into a
                # non-persistent buffer, and the same tensor is what aged
                # `diag_win_counts`.  The guard therefore compares integers with
                # integers instead of reconstructing the count from the rounded
                # mean (`last_mask`, kept as the [N] rate diagnostic it always
                # was).  `1e-3` is now a pure sanity margin, not a correction for
                # fp32 reduction error: the old `last_mask.sum() * T` side drifted
                # ≈ -2.4e-6 per block-forward, which at accum 16 was ~6e-4 of the
                # tolerance, biased, seed- and platform-dependent.
                exp_wins += sum(float(b.last_mask_wins.sum()) for _, b in blocks)

            # ---- guards (spec §5.3 clock rule, routing liveness) ------------
            got_wins = sum(float(b.diag_win_counts.sum()) for _, b in blocks) - before
            if abs(got_wins - exp_wins) > 1e-3:
                raise AssertionError(
                    f"win-count guard failed at step {step}: diag_win_counts grew by "
                    f"{got_wins:.1f} but the {n_micro} forwards selected {exp_wins:.1f} "
                    "experts — the autopoietic clock is counting replays (or missing forwards)"
                )
            if got_wins <= 0.0:
                raise AssertionError(f"no expert won any token at step {step}: routing is dead")
            if in_recompute():
                raise AssertionError("in_recompute() still true after backward: "
                                     "ckpt_context did not exit its recompute region")
            if RECOMPUTES["n"] == 0:
                raise AssertionError("no recompute entered during backward: the checkpoint "
                                     "context_fn is not wired, so the win-count guard above "
                                     "proves nothing about replays")

            # Deviation from the brief's "per accum window" gate: the clip to --max-grad-norm
            # (default 1.0) and the isfinite check run once per optimizer step on the accumulated
            # gradients -- one host sync per step instead of one per micro-batch, at the cost of a
            # non-finite micro-gradient skipping the whole step's update rather than being caught
            # mid-accumulation.
            grad_norm = float(torch.nn.utils.clip_grad_norm_(train, args.max_grad_norm))
            finite_grad = math.isfinite(grad_norm) and math.isfinite(step_loss)
            if not finite_grad:
                # Brief: non-finite grad norm -> skip this update, keep the run alive.
                log_line(run_dir, "log.jsonl", {"step": step, "skipped": "non-finite gradient",
                                                "loss": None, "grad_norm": None,
                                                "lr": optimizer.param_groups[0]["lr"],
                                                "lr_observer": optimizer.param_groups[1]["lr"]})
                optimizer.zero_grad(set_to_none=True)
                # No reset here (and none per step, §5.3): the skipped step's
                # forwards really did age ê / R, and the routing they observed was
                # real — rewinding it would pretend the step never happened.
                continue

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            loss_total += step_loss / n_micro
            steps_done += 1

            # Probe before logging so every logged line carries the dense/MoE numbers
            # of the step that produced it (log.jsonl keys are constant line to line).
            if not args.skip_ppl and (step == start_step or
                                      (step + 1) % args.eval_every == 0 or
                                      step == args.steps - 1):
                dense_metrics = ppl_pair(model, blocks, data, eval_starts, args.seq, device)
                log_line(run_dir, "eval.jsonl", {"step": step, "seq": args.seq,
                                                 "windows": len(eval_starts), **dense_metrics})

            if step % args.log_every == 0 or step == args.steps - 1:
                now = time.perf_counter()
                elapsed = max(now - t_prev, 1e-9)
                record = {
                    "step": step,
                    "loss": round(step_loss / n_micro, 4),
                    "loss_mean": round(loss_total / max(1, steps_done), 4),
                    "lr": optimizer.param_groups[0]["lr"],
                    "lr_observer": optimizer.param_groups[1]["lr"],
                    "grad_norm": round(grad_norm, 4),
                    "wins": round(got_wins, 1),
                    "top_k": top_k,
                    "tok_per_s": round(tokens_per_step / elapsed, 1),
                    "peak_MiB": round(torch.cuda.max_memory_allocated(0) / BYTES_PER_MIB, 1),
                    "reserved_MiB": round(torch.cuda.max_memory_reserved(0) / BYTES_PER_MIB, 1),
                    **diagnostics(blocks),
                }
                record.update(dense_metrics)
                log_line(run_dir, "log.jsonl", record)
                t_prev = now

            if step % args.diag_every == 0 or step == args.steps - 1:
                histogram(run_dir, step, blocks)
            if ((step + 1) % args.save_every == 0 or step == args.steps - 1):
                save_adapters(adapters_path, blocks, step + 1, args, manifest, stats=stats)

    except Exception as exc:  # noqa: BLE001 - classified right below
        if not _is_oom(exc):
            raise
        print(f"[oom] {type(exc).__name__} at seq={args.seq}: {str(exc)[:300]}", flush=True)
        print(f"[oom] peak allocated {torch.cuda.max_memory_allocated(0) / BYTES_PER_MIB:.0f} "
              f"MiB, reserved {torch.cuda.max_memory_reserved(0) / BYTES_PER_MIB:.0f} MiB",
              flush=True)
        return 1

    print(f"[done] steps {start_step}..{args.steps - 1}, peak "
          f"{torch.cuda.max_memory_allocated(0) / BYTES_PER_MIB:.0f} MiB allocated / "
          f"{torch.cuda.max_memory_reserved(0) / BYTES_PER_MIB:.0f} MiB reserved, "
          f"recomputes={RECOMPUTES['n']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
