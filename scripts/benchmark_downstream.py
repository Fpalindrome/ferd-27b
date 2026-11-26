"""Downstream head-to-head benchmark: upcycled ``dense`` vs ``full`` adapters.

PPL (scripts/eval_ppl_qwen38.py) is a proxy; this suite measures what the
frozen NF4 trunk + trained second-order MoE adapters actually *do*:

  1. GSM8K      — first 100 test problems, greedy decoding, exact final-number match
  2. HumanEval  — first 50 problems, greedy pass@1, sandboxed subprocess ``exec``
  3. NIAH + exact code copy — 2048 / 4096 / 8192 token contexts, 10 trials each,
                  exact string match
  4. Speed      — prefill/decode tok/s over 128 generated tokens + peak VRAM

``dense`` and ``full`` are the *same loaded model*: the blocks are installed
once and ``runs/train/adapters.pt`` loaded once (the exact eval_ppl_qwen38.py
contract, reused via import); ``dense`` = ``set_dense_only(True)`` (bit-identical
trunk), ``full`` = ``set_dense_only(False)``.  Every pass runs under
``prepare_pass`` (zeroed autopoietic clock + fixed seed) and ``model.eval()``,
so the autopoietic state never mutates and the two configs see identical data.

Results: ``runs/eval/downstream_benchmark.json`` + a markdown side-by-side table.

Usage (3090, quiet desktop — see docs/superpowers/plans/2026-11-21-gpu-runbook.md):

    python scripts/benchmark_downstream.py                 # full suite
    python scripts/benchmark_downstream.py --limit-scale 0.1   # quick smoke
"""
from __future__ import annotations

import os

# Must precede the first torch import (same rule as eval_ppl_qwen38.py /
# train_qwen38_3090.py: the allocator reads it at first CUDA use).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import contextlib
import io
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# cp1252 console codepage killed eval-t3 after a full pass (2026-11-22): no
# printable glyph may abort a multi-hour GPU run. No-op where the stream is
# not a real file (importing from an evaluation kernel).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Single source of truth for the load/install/adapters contract: the PPL eval
# script's functions are import-safe (main() is __main__-guarded).
import eval_ppl_qwen38 as ppl  # noqa: E402
from ferd_moe import set_dense_only  # noqa: E402
from ferd_moe.svd_init import load_init  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

BYTES_PER_MIB = 2 ** 20
CONFIGS = ("dense", "full")
NIAH_LENGTHS = (2048, 4096, 8192)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Downstream benchmark: dense vs full adapters "
                    "(GSM8K / HumanEval / NIAH+copy / speed)")
    p.add_argument("--checkpoint", default=None,
                   help="base model (default: runs/checkpoint/qwen38_fp4, "
                        "QWEN38_CHECKPOINT, or Qwen/Qwen3.8-27B)")
    p.add_argument("--adapters", default=str(REPO_ROOT / "runs" / "train" / "adapters.pt"))
    p.add_argument("--init", default=str(REPO_ROOT / "runs" / "init" / "init_N8_r16.safetensors"))
    p.add_argument("--out", default=str(REPO_ROOT / "runs" / "eval" / "downstream_benchmark.json"))
    p.add_argument("--data-dir", default=str(REPO_ROOT / "runs" / "data"))
    p.add_argument("--wikitext", default="Salesforce/wikitext")
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--no-4bit", action="store_true",
                   help="forbidden on a 3090 (27B bf16 needs ~54 GiB); dev only")
    p.add_argument("--gsm8k-n", type=int, default=100)
    p.add_argument("--gsm8k-max-new", type=int, default=512)
    p.add_argument("--humaneval-n", type=int, default=50)
    p.add_argument("--humaneval-max-new", type=int, default=768)
    p.add_argument("--niah-lengths", default="2048,4096,8192")
    p.add_argument("--niah-trials", type=int, default=10)
    p.add_argument("--niah-max-new", type=int, default=32)
    p.add_argument("--copy-snippet-tokens", type=int, default=96)
    p.add_argument("--copy-max-new", type=int, default=512)
    p.add_argument("--speed-prompt-tokens", type=int, default=1024)
    p.add_argument("--speed-decode-tokens", type=int, default=128)
    p.add_argument("--limit-scale", type=float, default=1.0,
                   help="shrink every trial count by this factor (smoke tests; "
                        "does not change context lengths)")
    return p.parse_args(argv)


def scaled(n: int, scale: float) -> int:
    return max(1, int(round(n * scale)))


# ---------------------------------------------------------------------------
# Greedy decoding (temperature=0 == argmax; manual loop so prefill and decode
# are timed separately and lm_head runs on the last position only — a full
# 8192-position logits tensor would be 4 GiB at vocab 248 320).
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_greedy(model, prompt_ids: torch.Tensor, max_new: int,
                    stop_ids: tuple[int, ...], device):
    """Returns (generated_ids, prefill_s, decode_s, decode_forwards)."""
    ids = prompt_ids.to(device)
    L = int(ids.shape[1])
    past = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1,
                position_ids=torch.arange(L, device=device).unsqueeze(0))
    past = out.past_key_values
    next_id = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    # The first generated token comes from the prefill forward; each further
    # decode forward produces exactly one token, so the loop feeds the last
    # token only when another token is actually wanted (no wasted forward).
    gen = []
    forwards = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(max_new):
        gen.append(int(next_id))
        if int(next_id) in stop_ids or step == max_new - 1:
            break
        out = model(input_ids=next_id, past_key_values=past, use_cache=True,
                    logits_to_keep=1,
                    position_ids=torch.full((1, 1), L + step, device=device))
        past = out.past_key_values
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        forwards += 1
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t0
    return gen, prefill_s, decode_s, forwards


def decode_text(tokenizer, ids) -> str:
    return tokenizer.decode(ids, skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)


# ---------------------------------------------------------------------------
# GSM8K — exact final numeric match
# ---------------------------------------------------------------------------
GSM8K_FEWSHOT = (
    "Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast "
    "every morning and bakes muffins for her friends every day with four. She "
    "sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
    "How much in dollars does she make every day at the farmers' market?\n"
    "Answer: Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day. She makes "
    "9 * 2 = <<9*2=18>>$18 every day at the farmer's market. The answer is 18.\n"
    "Question: A robe takes 2 bolts of blue fiber and half that much white "
    "fiber. How many bolts in total does it take?\n"
    "Answer: It takes 2/2=<<2/2=1>>1 bolt of white fiber. So the total amount "
    "of fabric is 2+1=<<2+1=3>>3 bolts of fabric. The answer is 3.\n"
    "Question: Josh decides to try flipping a house. He buys a house for "
    "$80,000 and then puts in $50,000 in repairs. This increased the value of "
    "the house by 150%. How much profit did he make?\n"
    "Answer: The cost of the house and repairs came out to 80,000+50,000="
    "<<80000+50000=130000>>130,000. He increased the value by 80,000*150%="
    "<<80000*1.5=120000>>120,000. So the new value is 120,000+80,000="
    "<<120000+80000=200000>>200,000. Profit is 200,000-130,000="
    "<<200000-130000=70000>>70,000. The answer is 70000.\n"
)

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_answer(text: str):
    """Final numeric answer: after 'The answer is' / '####' if present, else
    the last number in the completion."""
    m = re.findall(r"(?:the answer is|####)\s*:?\s*(-?\$?\s*-?[\d,]+(?:\.\d+)?)",
                   text, flags=re.IGNORECASE)
    if m:
        return m[-1]
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def _num(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def phase_gsm8k(ctx, config) -> dict:
    from datasets import load_dataset
    args = ctx["args"]
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = scaled(args.gsm8k_n, args.limit_scale)
    tok = ctx["tokenizer"]
    eos = tok.eos_token_id
    stop_ids = tuple(i for i in (eos,) if i is not None)
    # 'Question:' as a stop *string*: cut the completion at the next few-shot
    # boundary the base model may hallucinate.
    correct = 0
    details = []
    for idx in range(n):
        row = ds[idx]
        prompt = (GSM8K_FEWSHOT + "Question: " + row["question"] + "\nAnswer:")
        ids = tok(prompt, return_tensors="pt").input_ids
        gen, _, _, _ = generate_greedy(ctx["model"], ids, args.gsm8k_max_new,
                                       stop_ids, ctx["device"])
        text = decode_text(tok, gen)
        cut = text.find("Question:")
        if cut != -1:
            text = text[:cut]
        pred = _num(extract_answer(text))
        gold = _num(row["answer"].split("####")[-1])
        ok = pred is not None and gold is not None and abs(pred - gold) < 1e-6
        correct += ok
        details.append({"idx": idx, "gold": gold, "pred": pred, "ok": bool(ok)})
        print(f"[gsm8k] {config} {idx + 1}/{n} {'OK ' if ok else 'MISS'} "
              f"gold={gold} pred={pred}", flush=True)
    return {"n": n, "correct": correct, "accuracy": correct / n, "items": details}


# ---------------------------------------------------------------------------
# HumanEval — greedy pass@1, sandboxed execution
# ---------------------------------------------------------------------------
# The sandbox is a subprocess (own process, own interpreter, -I isolated, -B
# no bytecode, temp cwd, wall-clock timeout) plus an import denylist inside
# the child.  That contains accidental damage/hangs from model output; it is
# NOT a hardened jail against a deliberately hostile snippet — the candidate
# runs as this user.  Documented deliberately: HumanEval solutions legitimately
# import typing/itertools/math, so a network/filesystem denylist is the line.
_SANDBOX_DENY = ("os", "sys", "subprocess", "socket", "shutil", "pathlib",
                 "ctypes", "multiprocessing", "threading", "urllib", "requests",
                 "http", "webbrowser", "builtins", "importlib", "resource",
                 "signal", "pty", "tempfile")

_SANDBOX_RUNNER = '''
"""Exec candidate.py then tests.py in one restricted namespace. Exit 0 = pass."""
import builtins, sys

DENY = set({deny!r})
_real_import = builtins.__import__

# Path sanitization first: the interpreter would otherwise inherit every
# sys.path entry from the parent env (repo src/, site-packages .pth hooks).
# Rebuild the minimal allowed path: stdlib + system/user site-packages
# (numpy is a --user install on this box; the -I switch used to hide it and
# silently killed EvalPlus tests' "import numpy").  Allowed-module *imports*
# are still guarded by DENY below.
import site as _site, os as _os
site_dir = _os.path.join(sys.base_exec_prefix, "Lib", "site-packages")
dlls = _os.path.join(sys.base_exec_prefix, "DLLs")
user_site = _site.getusersitepackages()
_allowed = [p for p in (getattr(sys, "_home", ""),
                        _os.path.dirname(_os.__file__), dlls, site_dir,
                        user_site) if p]
sys.path[:] = [p for p in _allowed if _os.path.isdir(p)]

def _guarded_import(name, *a, **k):
    root = name.split(".")[0]
    if root in DENY:
        raise ImportError("sandbox: import of " + repr(root) + " is denied")
    return _real_import(name, *a, **k)

class _Restricted(dict):
    def __getitem__(self, key):
        if key == "__import__":
            return _guarded_import
        return dict.__getitem__(self, key)

# Pre-import the stdlib HumanEval solutions legitimately need (typing pulls
# sys, inspect pulls importlib — those roots are denied *after* this point,
# so an allowed module's own transitive imports still resolve).  numpy is
# pre-imported for the same reason: EvalPlus test files import it, and
# numpy/__init__.py's own `import os` would hit the deny-guard mid-import.
for _m in ("typing", "math", "cmath", "itertools", "collections", "functools",
           "re", "statistics", "json", "string", "heapq", "bisect", "operator",
           "random", "decimal", "fractions", "copy", "enum", "dataclasses",
           "textwrap", "unicodedata", "datetime", "time", "numbers", "array",
           "numpy"):
    try:
        _real_import(_m)
    except Exception:
        pass

with open(sys.argv[1], "r", encoding="utf-8") as f:
    candidate = f.read()
with open(sys.argv[2], "r", encoding="utf-8") as f:
    tests = f.read()

# Restrict only after the runner's own file reads: the candidate never sees
# open/input/breakpoint or an unguarded __import__.  The snapshot into ns is
# taken AFTER the restriction so the copy cannot carry the originals.
builtins.__dict__["__import__"] = _guarded_import
for bad in ("open", "input", "breakpoint"):
    builtins.__dict__.pop(bad, None)
ns = {{"__name__": "__sandbox__", "__builtins__": _Restricted(vars(builtins))}}
exec(compile(candidate, "candidate.py", "exec"), ns)
exec(compile(tests, "tests.py", "exec"), ns)
'''


def _run_sandboxed(candidate: str, tests: str, timeout: float = 10.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="he-sbx-") as td:
        runner = Path(td) / "runner.py"
        cand = Path(td) / "candidate.py"
        tst = Path(td) / "tests.py"
        runner.write_text(_SANDBOX_RUNNER.format(deny=list(_SANDBOX_DENY)),
                          encoding="utf-8")
        cand.write_text(candidate, encoding="utf-8")
        tst.write_text(tests, encoding="utf-8")
        try:
            proc = subprocess.run(
                # -S: no .pth execution at startup; -B: no bytecode writes.
                # (No -I: isolated mode drops user-site — where numpy lives
                # here — which silently broke EvalPlus test imports; sys.path
                # is rebuilt inside the runner instead.)
                [sys.executable, "-S", "-B", str(runner), str(cand), str(tst)],
                cwd=td, timeout=timeout, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return proc.returncode == 0, (tail[-1][:200] if tail else "")


def phase_humaneval(ctx, config) -> dict:
    from datasets import load_dataset
    args = ctx["args"]
    ds = load_dataset("openai/openai_humaneval", split="test")
    n = scaled(args.humaneval_n, args.limit_scale)
    tok = ctx["tokenizer"]
    eos = tok.eos_token_id
    stop_ids = tuple(i for i in (eos,) if i is not None)
    stops = ("\nclass ", "\ndef ", "\nif __name__", "```", "\n# ")
    passed = 0
    details = []
    for idx in range(n):
        row = ds[idx]
        ids = tok(row["prompt"], return_tensors="pt").input_ids
        gen, _, _, _ = generate_greedy(ctx["model"], ids, args.humaneval_max_new,
                                       stop_ids, ctx["device"])
        text = decode_text(tok, gen)
        cut = min((text.find(s) for s in stops if text.find(s) != -1), default=-1)
        completion = text if cut == -1 else text[:cut]
        candidate = row["prompt"] + completion
        ok, why = _run_sandboxed(candidate, row["test"])
        passed += ok
        details.append({"idx": idx, "task_id": row["task_id"], "ok": bool(ok),
                        "why": "" if ok else why})
        print(f"[humaneval] {config} {idx + 1}/{n} {row['task_id']} "
              f"{'PASS' if ok else 'FAIL: ' + why}", flush=True)
    return {"n": n, "passed": passed, "pass_at_1": passed / n, "items": details}


# ---------------------------------------------------------------------------
# Needle-in-a-Haystack + Exact Code Copy
# ---------------------------------------------------------------------------
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _random_code(rng: random.Random) -> str:
    parts = ["".join(rng.choice(_CODE_ALPHABET) for _ in range(4)) for _ in range(3)]
    return "-".join(parts)


def _filler(ctx, rng: random.Random, n_tokens: int) -> list[int]:
    """``n_tokens`` of real English (WikiText-2 test stream) from a random
    offset — the haystack.  The stream is eval-only data, never trained on."""
    stream = ctx["filler_stream"]
    span = int(stream.numel())
    start = rng.randrange(0, max(1, span - n_tokens - 1))
    return stream[0, start:start + n_tokens].tolist()


def _needle_prompt(ctx, rng: random.Random, length: int):
    tok = ctx["tokenizer"]
    code = _random_code(rng)
    needle = f" The secret code is {code}. "
    question = ("\n\nQuestion: What is the secret code mentioned in the passage "
                "above? Answer with only the code.\nAnswer:")
    needle_ids = tok(needle, add_special_tokens=False).input_ids
    question_ids = tok(question, add_special_tokens=False).input_ids
    filler = _filler(ctx, rng, length - len(needle_ids) - len(question_ids))
    depth = rng.randrange(0, len(filler))
    ids = filler[:depth] + needle_ids + filler[depth:] + question_ids
    return ids, code


def phase_niah(ctx, config) -> dict:
    args = ctx["args"]
    tok = ctx["tokenizer"]
    lengths = [int(x) for x in args.niah_lengths.split(",")]
    trials = scaled(args.niah_trials, args.limit_scale)
    eos = tok.eos_token_id
    stop_ids = tuple(i for i in (eos,) if i is not None)
    per_length = {}
    for length in lengths:
        rng = random.Random(args.seed + length)  # identical trials for both configs
        hits = 0
        items = []
        for t in range(trials):
            ids, code = _needle_prompt(ctx, rng, length)
            gen, _, _, _ = generate_greedy(ctx["model"], torch.tensor([ids]),
                                           args.niah_max_new, stop_ids, ctx["device"])
            text = decode_text(tok, gen)
            ok = code in text
            hits += ok
            items.append({"trial": t, "code": code, "ok": bool(ok),
                          "out": text[:120]})
            print(f"[niah] {config} ctx={length} trial={t + 1}/{trials} "
                  f"{'HIT' if ok else 'MISS'} code={code}", flush=True)
        per_length[str(length)] = {"trials": trials, "hits": hits,
                                   "exact_match_rate": hits / trials,
                                   "items": items}
    return per_length


def _code_snippet(rng: random.Random, approx_tokens: int) -> str:
    """Deterministic, self-contained Python with unique identifiers (so an
    exact-match copy cannot be guessed from priors)."""
    lines = []
    i = 0
    while True:
        name = f"v_{_random_code(rng).replace('-', '').lower()}"
        lines.append(f"def fn_{name}(x_{name}):")
        lines.append(f"    acc_{name} = x_{name} * {rng.randrange(3, 97)} + {rng.randrange(1, 13)}")
        lines.append(f"    if acc_{name} % {rng.randrange(2, 7)} == 0:")
        lines.append(f"        acc_{name} = acc_{name} // {rng.randrange(2, 5)}")
        lines.append(f"    return acc_{name}  # {name}")
        i += 1
        if i * 60 >= approx_tokens:  # ~60 tokens per 5-line block, measured below
            break
    return "\n".join(lines) + "\n"


def _copy_prompt(ctx, rng: random.Random, length: int):
    tok = ctx["tokenizer"]
    snippet = _code_snippet(rng, args_snippet := ctx["args"].copy_snippet_tokens)
    snip_ids = tok("```python\n" + snippet + "```\n", add_special_tokens=False).input_ids
    instr = ("\n\nTask: Reproduce the python code block from the passage above "
             "exactly, character for character, inside a single ```python "
             "fence. Nothing else.\n\n```python\n")
    instr_ids = tok(instr, add_special_tokens=False).input_ids
    head = tok("Passage:\n", add_special_tokens=False).input_ids
    filler = _filler(ctx, rng, length - len(snip_ids) - len(instr_ids) - len(head))
    depth = rng.randrange(0, len(filler))
    ids = (head + filler[:depth] + snip_ids + filler[depth:] + instr_ids)
    return ids, snippet


def phase_copy(ctx, config) -> dict:
    args = ctx["args"]
    tok = ctx["tokenizer"]
    lengths = [int(x) for x in args.niah_lengths.split(",")]
    trials = scaled(args.niah_trials, args.limit_scale)
    eos = tok.eos_token_id
    stop_ids = tuple(i for i in (eos,) if i is not None)
    per_length = {}
    for length in lengths:
        rng = random.Random(args.seed + 7_000_000 + length)
        hits = 0
        items = []
        for t in range(trials):
            ids, snippet = _copy_prompt(ctx, rng, length)
            gen, _, _, _ = generate_greedy(ctx["model"], torch.tensor([ids]),
                                           args.copy_max_new, stop_ids, ctx["device"])
            text = decode_text(tok, gen)
            fence = text.find("```")
            body = text[:fence] if fence != -1 else text
            ok = body.rstrip("\n") == snippet.rstrip("\n")
            hits += ok
            items.append({"trial": t, "ok": bool(ok),
                          "first_diff": _first_diff(body, snippet)})
            print(f"[copy] {config} ctx={length} trial={t + 1}/{trials} "
                  f"{'EXACT' if ok else 'DIFF'} ({items[-1]['first_diff']})", flush=True)
        per_length[str(length)] = {"trials": trials, "hits": hits,
                                   "exact_match_rate": hits / trials,
                                   "items": items}
    return per_length


def _first_diff(a: str, b: str, width: int = 24) -> str:
    for i, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            return f"pos {i}: got {ca!r} want {cb!r}"
    if len(a) != len(b):
        return f"length {len(a)} vs {len(b)}"
    return "identical"


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------
def phase_speed(ctx, config) -> dict:
    args = ctx["args"]
    tok = ctx["tokenizer"]
    stream = ctx["filler_stream"]
    ids = stream[:, :args.speed_prompt_tokens].clone()
    eos = tok.eos_token_id
    stop_ids = tuple(i for i in (eos,) if i is not None)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    gen, prefill_s, decode_s, forwards = generate_greedy(
        ctx["model"], ids, args.speed_decode_tokens, stop_ids, ctx["device"])
    peak_mib = torch.cuda.max_memory_allocated(0) / BYTES_PER_MIB
    n = len(gen)
    out = {
        "prompt_tokens": int(ids.shape[1]),
        "generated_tokens": n,
        "decode_forwards": forwards,
        "prefill_s": round(prefill_s, 4),
        "decode_s": round(decode_s, 4),
        "prefill_tok_per_s": round(int(ids.shape[1]) / prefill_s, 2),
        # one token per decode forward (the first token came from prefill)
        "decode_tok_per_s": round(forwards / decode_s, 2) if decode_s > 0 else None,
        "peak_MiB": round(peak_mib, 1),
    }
    print(f"[speed] {config} prefill {out['prefill_tok_per_s']} tok/s "
          f"({out['prompt_tokens']} tok in {out['prefill_s']}s), "
          f"decode {out['decode_tok_per_s']} tok/s ({n} tok in {out['decode_s']}s), "
          f"peak {out['peak_MiB']} MiB", flush=True)
    return out


# ---------------------------------------------------------------------------
# Config switching + reporting
# ---------------------------------------------------------------------------
def set_config(ctx, config: str) -> None:
    """dense = trunk-only bypass; full = adapters active.  Both under a zeroed
    autopoietic clock and the fixed seed (the eval script's prepare_pass)."""
    model = ctx["model"]
    set_dense_only(model, config == "dense")
    ppl.prepare_pass(model, ctx["args"].seed)
    torch.cuda.empty_cache()
    print(f"[config] {config}: dense_only={config == 'dense'}, "
          f"autopoietic state reset, seed={ctx['args'].seed}", flush=True)


def _delta(d, f):
    if isinstance(d, (int, float)) and isinstance(f, (int, float)):
        return round(f - d, 4)
    return None


def build_table(results: dict) -> str:
    rows = []

    def add(label, getter, fmt="{:.4f}", pct=False):
        d, f = getter(results["dense"]), getter(results["full"])
        dd = _delta(d, f)
        s = (lambda v: "—" if v is None else (f"{v * 100:.1f}%" if pct else fmt.format(v)))
        rows.append((label, s(d), s(f), "—" if dd is None else
                     (f"{dd * 100:+.1f}pp" if pct else f"{dd:+.4g}")))

    add("GSM8K accuracy", lambda r: r["gsm8k"]["accuracy"], pct=True)
    add("HumanEval pass@1", lambda r: r["humaneval"]["pass_at_1"], pct=True)
    for length in results["dense"]["niah"]:
        add(f"NIAH exact match @{length}",
            lambda r, L=length: r["niah"][L]["exact_match_rate"], pct=True)
    for length in results["dense"]["copy"]:
        add(f"Code copy exact @{length}",
            lambda r, L=length: r["copy"][L]["exact_match_rate"], pct=True)
    add("Prefill tok/s", lambda r: r["speed"]["prefill_tok_per_s"], fmt="{:.1f}")
    add("Decode tok/s", lambda r: r["speed"]["decode_tok_per_s"], fmt="{:.1f}")
    add("Peak VRAM MiB", lambda r: r["speed"]["peak_MiB"], fmt="{:.0f}")

    lines = ["", "| Metric | dense | full | delta (full − dense) |",
             "|---|---:|---:|---:|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    if args.checkpoint is None:
        run = REPO_ROOT / "runs" / "checkpoint" / "qwen38_fp4"
        args.checkpoint = (str(run) if run.exists()
                           else os.environ.get("QWEN38_CHECKPOINT")
                           or "Qwen/Qwen3.8-27B")
    adapters_path = Path(args.adapters)
    if not adapters_path.exists():
        print(f"[bench] {adapters_path} missing — 'full' would be meaningless",
              file=sys.stderr, flush=True)
        return 2
    init_path = Path(args.init)
    if not init_path.exists():
        print(f"[bench] init artifact missing: {init_path}", file=sys.stderr, flush=True)
        return 2
    if not torch.cuda.is_available():
        print("[bench] CUDA required (3090 benchmark)", file=sys.stderr, flush=True)
        return 2

    per_layer, manifest = load_init(init_path)
    print(f"[init] {init_path.name}: layers={manifest['layers']} n={manifest['n']} "
          f"rank={manifest['rank']}", flush=True)

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"[gpu] {props.name} {torch.cuda.mem_get_info(0)[1] / BYTES_PER_MIB:.0f} MiB "
          f"total ({torch.cuda.mem_get_info(0)[0] / BYTES_PER_MIB:.0f} MiB free)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    filler = ppl.build_or_load_wikitext_test(args, tokenizer)  # eval-only stream
    model = ppl.load_model(args)
    ppl.assert_quantized(model, int(manifest["layers"][0]))
    model.eval()

    niah_lengths = [int(x) for x in args.niah_lengths.split(",")]
    blocks, _stats = ppl.install_adapter(model, per_layer, manifest)
    ameta = ppl.load_adapters(
        adapters_path, blocks,
        {"n": manifest["n"], "rank": manifest["rank"],
         "checkpoint": str(args.checkpoint), "seq": max(niah_lengths)})
    print(f"[adapters] step={ameta.get('step')} from {adapters_path}", flush=True)

    ctx = {"model": model, "tokenizer": tokenizer, "args": args,
           "device": device, "filler_stream": filler.to(device)}

    phases = (("gsm8k", phase_gsm8k), ("humaneval", phase_humaneval),
              ("niah", phase_niah), ("copy", phase_copy), ("speed", phase_speed))
    results: dict[str, dict] = {c: {} for c in CONFIGS}
    t_start = time.time()
    for config in CONFIGS:
        set_config(ctx, config)
        for name, fn in phases:
            print(f"[bench] ===== {config} / {name} =====", flush=True)
            results[config][name] = fn(ctx, config)
            torch.cuda.empty_cache()

    payload = {
        "meta": {
            "checkpoint": str(args.checkpoint),
            "adapters": str(adapters_path),
            "adapters_step": ameta.get("step"),
            "init": str(init_path),
            "seed": args.seed,
            "git": _git_sha(),
            "gpu": props.name,
            "torch": torch.__version__,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "wall_s": round(time.time() - t_start, 1),
            "configs": list(CONFIGS),
            "decoding": "greedy (argmax, temperature=0)",
        },
        "results": results,
        "delta": {
            "gsm8k_accuracy": _delta(results["dense"]["gsm8k"]["accuracy"],
                                     results["full"]["gsm8k"]["accuracy"]),
            "humaneval_pass_at_1": _delta(results["dense"]["humaneval"]["pass_at_1"],
                                          results["full"]["humaneval"]["pass_at_1"]),
            "niah_exact_match_rate": {
                L: _delta(results["dense"]["niah"][L]["exact_match_rate"],
                          results["full"]["niah"][L]["exact_match_rate"])
                for L in results["dense"]["niah"]},
            "copy_exact_match_rate": {
                L: _delta(results["dense"]["copy"][L]["exact_match_rate"],
                          results["full"]["copy"][L]["exact_match_rate"])
                for L in results["dense"]["copy"]},
            "prefill_tok_per_s": _delta(results["dense"]["speed"]["prefill_tok_per_s"],
                                        results["full"]["speed"]["prefill_tok_per_s"]),
            "decode_tok_per_s": _delta(results["dense"]["speed"]["decode_tok_per_s"],
                                       results["full"]["speed"]["decode_tok_per_s"]),
            "peak_MiB": _delta(results["dense"]["speed"]["peak_MiB"],
                               results["full"]["speed"]["peak_MiB"]),
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[bench] wrote {out_path}", flush=True)
    print(build_table(results), flush=True)
    return 0


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
