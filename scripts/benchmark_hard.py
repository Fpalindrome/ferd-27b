"""Hard-suite downstream benchmark: upcycled ``dense`` vs ``full`` adapters.

Companion to scripts/benchmark_downstream.py — same model+adapters contract
(the loader, greedy decoder, sandbox and needle helpers are reused via import,
same ``prepare_pass`` + ``model.eval()`` discipline, ``dense`` =
``set_dense_only(True)`` on the one loaded model):

  1. MATH-500     — first 100 test problems, greedy decoding, final \\boxed{}
                    answer with numeric + symbolic (sympy) equivalence
  2. GPQA         — 198 diamond questions, official 0-shot chain-of-thought
                    prompt, final A/B/C/D letter extraction
                    (Idavidrein/gpqa, config gpqa_diamond; gated: HF token
                    read from the repo .env when HF_TOKEN is unset; a public
                    MC mirror is available via --gpqa-dataset)
  3. HumanEval+   — all 164 problems, EvalPlus adversarial test suites shipped
                    in evalplus/humanevalplus, strict sandbox, greedy pass@1
  4. Multi-needle — 4 distinct passcodes hidden in 16 384-token WikiText-2
                    haystacks (eval-only stream), 10 trials, exact all-4 recall

Results: ``runs/eval/hard_benchmark.json`` + a markdown side-by-side table.

Usage:

    python scripts/benchmark_hard.py                    # full suite
    python scripts/benchmark_hard.py --phase gpqa       # one benchmark:
                                                        # dense vs full, then
                                                        # the comparison table
    python scripts/benchmark_hard.py                    # re-run: finished
                                                        # phases and items
                                                        # resume from --out
    python scripts/benchmark_hard.py --limit-scale 0.1  # smoke (shrinks trials)
    python scripts/benchmark_hard.py --gpqa-dataset hendrydong/gpqa_diamond_mc \
        --gpqa-format lettered                          # gated-free mirror
    python scripts/benchmark_hard.py --recover-log LOG  # seed progress from
                                                        # a pre-checkpoint log
"""
from __future__ import annotations

import os

# Must precede the first torch import (same rule as eval_ppl_qwen38.py: the
# allocator reads it at first CUDA use).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# cp1252 console codepage must never abort a multi-hour GPU run (see
# benchmark_downstream.py header). No-op where the stream is not a real file
# (e.g. importing this module from an evaluation kernel).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import benchmark_downstream as bd  # noqa: E402  (loader contract + helpers)
import eval_ppl_qwen38 as ppl  # noqa: E402
from ferd_moe.svd_init import load_init  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

CONFIGS = ("dense", "full")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Hard benchmark: dense vs full adapters "
                    "(MATH-500 / GPQA diamond / HumanEval+ / 4-needle 16k)")
    # loader contract (identical defaults to benchmark_downstream.py)
    p.add_argument("--checkpoint", default=None,
                   help="base model (default: runs/checkpoint/qwen38_fp4, "
                        "QWEN38_CHECKPOINT, or Qwen/Qwen3.8-27B)")
    p.add_argument("--adapters", default=str(REPO_ROOT / "runs" / "train" / "adapters.pt"))
    p.add_argument("--init", default=str(REPO_ROOT / "runs" / "init" / "init_N8_r16.safetensors"))
    p.add_argument("--out", default=str(REPO_ROOT / "runs" / "eval" / "hard_benchmark.json"))
    p.add_argument("--data-dir", default=str(REPO_ROOT / "runs" / "data"))
    p.add_argument("--wikitext", default="Salesforce/wikitext")
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--no-4bit", action="store_true",
                   help="forbidden on a 3090 (27B bf16 needs ~54 GiB); dev only")
    p.add_argument("--limit-scale", type=float, default=1.0,
                   help="shrink every trial count by this factor (smoke tests; "
                        "does not change context lengths)")
    # suite
    p.add_argument("--math-dataset", default="HuggingFaceH4/MATH-500")
    p.add_argument("--math-n", type=int, default=100)
    p.add_argument("--math-max-new", type=int, default=1024)
    p.add_argument("--gpqa-dataset", default="Idavidrein/gpqa")
    p.add_argument("--gpqa-config", default="gpqa_diamond")
    p.add_argument("--gpqa-split", default="auto",
                   help="split of the gated dataset; 'auto' picks the 198-row "
                        "one (works for the gated original and public mirrors)")
    p.add_argument("--gpqa-format", default="auto", choices=("auto", "original", "lettered"),
                   help="original: Question + Correct/Incorrect Answer columns "
                        "(choices shuffled with a fixed seed); lettered: "
                        "problem text already contains (A)-(D) and the gold "
                        "letter is \\boxed{} in 'solution' (public mirrors)")
    p.add_argument("--gpqa-max-new", type=int, default=1024)
    p.add_argument("--skip-gpqa", action="store_true")
    p.add_argument("--humanevalplus-dataset", default="evalplus/humanevalplus")
    p.add_argument("--humanevalplus-n", type=int, default=164)
    p.add_argument("--humanevalplus-max-new", type=int, default=768)
    p.add_argument("--sandbox-timeout", type=float, default=20.0)
    p.add_argument("--needle-context", type=int, default=16384)
    p.add_argument("--needle-count", type=int, default=4)
    p.add_argument("--needle-trials", type=int, default=10)
    p.add_argument("--needle-max-new", type=int, default=128)
    # checkpointing / partial runs
    p.add_argument("--phase", default="all",
                   help="comma list of math,gpqa,humaneval,needles (or 'all'); "
                        "each requested phase runs both configs, checkpoints "
                        "item-by-item into --out, then prints the comparison "
                        "table for everything accumulated so far")
    p.add_argument("--config", default="both", choices=("both", "dense", "full"),
                   help="which adapter config(s) to run (default: both, so "
                        "every phase comparison is complete)")
    p.add_argument("--restart", action="store_true",
                   help="ignore any --out progress, re-run everything fresh")
    p.add_argument("--recover-log", metavar="PATH", default=None,
                   help="seed --out progress from an older run's console log "
                        "(pre-checkpoint runs); pass the SAME benchmark args "
                        "used for that run; needles cannot be recovered "
                        "(per-code hits are not in the log)")
    return p.parse_args(argv)


def scaled(n: int, scale: float) -> int:
    return max(1, int(round(n * scale)))


def _stop_ids(tok) -> tuple[int, ...]:
    eos = tok.eos_token_id
    return tuple(i for i in (eos,) if i is not None)


# ---------------------------------------------------------------------------
# Checkpointing — --out doubles as the resume file: every finished item is
# persisted before the next one starts, so a kill costs at most the item in
# flight, and a re-run resumes item-by-item (also across invocations: the
# final payload keeps the same "progress" blob inside it).
# ---------------------------------------------------------------------------
def _fp(**kw) -> str:
    import hashlib
    return hashlib.sha1(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:16]


def _fp_math(args, n):
    return _fp(phase="math", dataset=args.math_dataset, n=n,
               max_new=args.math_max_new, seed=args.seed)


def _fp_gpqa(args, n):
    return _fp(phase="gpqa", dataset=args.gpqa_dataset, fmt=args.gpqa_format,
               n=n, max_new=args.gpqa_max_new, seed=args.seed)


def _fp_he(args, n):
    return _fp(phase="humanevalplus", dataset=args.humanevalplus_dataset, n=n,
               max_new=args.humanevalplus_max_new, seed=args.seed,
               timeout=args.sandbox_timeout)


def _fp_needles(args, trials):
    return _fp(phase="needles", length=args.needle_context,
               count=args.needle_count, trials=trials,
               max_new=args.needle_max_new, seed=args.seed)


def load_ckpt(path: Path) -> dict:
    """Resume progress from --out (checkpoint format or finished payload)."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if isinstance(data, dict) and isinstance(data.get("progress"), dict):
            return data["progress"]
    return {}


def save_ckpt(path: Path, progress: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "progress": progress}, indent=1),
                   encoding="utf-8")
    tmp.replace(path)


def _prior_items(ctx, config, phase, fp, key) -> dict:
    """Already-finished items of a phase, keyed by item index — only when
    they form the contiguous 0..k prefix and the fingerprint matches."""
    if ctx["args"].restart:
        return {}
    e = ctx["ckpt"].get(config, {}).get(phase)
    if e and e.get("fp") == fp:
        d = {it[key]: it for it in e.get("items", [])}
        if set(d) == set(range(len(d))):
            return d
    return {}


def _persist(ctx, config, phase, fp, items, total, extra=None) -> None:
    entry = {"fp": fp, "items": items, "n_target": total}
    if extra:
        entry.update(extra)
    ctx["ckpt"].setdefault(config, {})[phase] = entry
    save_ckpt(ctx["ckpt_path"], ctx["ckpt"])


def _drive(ctx, config, phase, fp, total, key, make, log) -> list:
    """Shared item loop: resumed items replay from the checkpoint without
    GPU, each fresh item (already printed by make) is persisted at once."""
    prior = _prior_items(ctx, config, phase, fp, key)
    items = []
    for i in range(total):
        if i in prior:
            it = dict(prior[i])
            print(f"{log(i, it)} [resume]", flush=True)
        else:
            it = make(i)
            _persist(ctx, config, phase, fp, items + [it], total)
        items.append(it)
    return items


def _summary(phase, entry) -> dict:
    """Phase summary recomputed from checkpoint items (resumed + fresh)."""
    items = entry["items"]
    n = entry.get("n_target", len(items))
    if phase == "needles":
        count = entry.get("count") or (len(items[0]["ok"]) if items else 0)
        all4 = sum(1 for it in items if all(it["ok"]))
        per = [sum(1 for it in items
                   if c < len(it["ok"]) and it["ok"][c])
               for c in range(count)] if count else []
        return {"trials": n, "done": len(items),
                "context": entry.get("context"), "count": count,
                "all4_hits": all4, "all4_recall": all4 / n if n else None,
                "per_code_hits": per,
                "per_code_recall": [h / n if n else 0 for h in per],
                "items": items}
    ok = sum(1 for it in items if it["ok"])
    if phase == "humanevalplus":
        return {"n": n, "passed": ok, "pass_at_1": ok / n if n else None,
                "items": items}
    key = "solved" if phase == "math" else "correct"
    return {"n": n, key: ok, "accuracy": ok / n if n else None,
            "items": items}


def _results_from(progress: dict) -> dict:
    return {config: {name: _summary(name, e) for name, e in phases.items()}
            for config, phases in progress.items()}


# ---------------------------------------------------------------------------
# HF gate token — read before any datasets/hub call, never printed
# ---------------------------------------------------------------------------
def load_hf_token() -> str | None:
    """HF_TOKEN from the environment, else the repo .env (accepts the typo'd
    '.emv' the token was dropped as).  Returns the token; also exports it."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for name in (".env", ".emv"):
        p = REPO_ROOT / name
        if p.exists():
            m = re.search(r"^HF_TOKEN\s*=\s*(\S+)",
                          p.read_text(encoding="utf-8", errors="replace"), re.M)
            if m:
                tok = m.group(1).strip().strip("\"'")
                os.environ["HF_TOKEN"] = tok
                os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", tok)
                return tok
    return None


# ---------------------------------------------------------------------------
# MATH-500 — boxed final answer, numeric + symbolic equivalence
# ---------------------------------------------------------------------------
MATH_PROMPT = ("{problem}\n\nSolve the problem. Simplify the final answer as "
               "much as possible and put it inside \\boxed{{}}.\n")


def extract_boxed(text: str) -> str | None:
    """Last well-balanced \\boxed{...} content."""
    i = text.rfind("\\boxed")
    if i == -1:
        return None
    j = i + len("\\boxed")
    while j < len(text) and text[j] != "{":
        j += 1
    if j >= len(text):
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def _norm_math(s: str) -> str:
    s = s.strip().strip(".").strip()
    s = s.replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    # inner-space trim: tuple/interval answers differ only by delimiter spaces
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    # union spacing is parse-neutral: "a \cup ( b" == "a \cup(b"
    s = re.sub(r"\s*\\cup\s*", r"\\cup", s)
    # comma spacing is decoration: "a,\ b" == "a,b" in list/tuple answers
    s = re.sub(r",\s+", ",", s)
    for dead in ("\\!", "\\,", "\\;", "\\:"):
        s = s.replace(dead, "")
    s = s.replace("~", " ")
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    # Mixed numbers ("1 3/4", "4\frac{2}{3}") -> exact improper fractions, so
    # they compare equal to 14/3-style golds instead of 4*2/3.
    s = re.sub(r"(?<!\d)(\d+) ?\\frac\{(\d+)\}\{(\d+)\}",
               lambda m: f"({int(m.group(1)) * int(m.group(3)) + int(m.group(2))})/({m.group(3)})", s)
    s = re.sub(r"(?<!\d)(\d+) (\d+)/(\d+)",
               lambda m: f"({int(m.group(1)) * int(m.group(3)) + int(m.group(2))})/({m.group(3)})", s)
    s = s.replace("\\cdot", "*")
    s = re.sub(r"\\(?:text|mathrm|textrm|operatorname)\{([^{}]*)\}",
               r"\1", s)
    s = s.replace("\\%", "%")
    s = re.sub(r"\\([\{\}\|])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _as_float(s: str) -> float | None:
    s = s.replace(",", "").replace("_", "").strip()
    pct = s.endswith("%") and not s.endswith("%%")
    if pct:
        s = s.rstrip("%").strip()
    m = re.fullmatch(r"\\frac\{(-?[\d.]+)\}\{([\d.]+)\}", s)
    if m:
        try:
            v = float(m.group(1)) / float(m.group(2))
            return v / 100 if pct else v
        except ZeroDivisionError:
            return None
    m = re.fullmatch(r"\((-?[\d.]+)\)\s*/\s*\((-?[\d.]+)\)", s)
    if m:
        try:
            v = float(m.group(1)) / float(m.group(2))
            return v / 100 if pct else v
        except ZeroDivisionError:
            return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v / 100 if pct else v


def _set_members(s: str):
    if not (s.startswith("{") and s.endswith("}")):
        return None
    body = s[1:-1]
    parts = []
    depth, cur = 0, ""
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()] or None


def _sympy_expr(s: str):
    """LaTeX-ish string -> sympy (no free symbols), else None."""
    try:
        from sympy.parsing.latex import parse_latex
        import sympy
        e = parse_latex(s)
        if e.free_symbols:
            raise ValueError("free symbols")
        return e
    except Exception:
        pass
    import sympy
    out = s
    for _ in range(4):
        out2 = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", out)
        if out2 == out:
            break
        out = out2
    out = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", out)
    out = re.sub(r"\\arctan\b", "atan", out)
    out = re.sub(r"\\arcsin\b", "asin", out)
    out = re.sub(r"\\arccos\b", "acos", out)
    out = re.sub(r"\\(?:sin|cos|tan|sec|csc|cot|ln|log|exp|abs|floor|ceil)\b",
                 lambda m: m.group(0)[1:], out)
    out = out.replace("\\pi", "pi").replace("\\infty", "oo")
    out = out.replace("\\gamma", "EulerGamma")
    # 90^\circ and 90 are the same angle measure; the unit is grading noise
    # ("\\degree" must go BEFORE "\\deg" or "90\\degree" turns into "90ree")
    out = out.replace("^\\circ", "").replace("\\degree", "").replace("\\deg", "")
    # numerator-only "\frac{7}" is a malformed macro: take its number
    out = re.sub(r"\\frac\{([^{}]*)\}(?![\s{]*\\frac)", r"(\1)", out)
    out = re.sub(r"\\[a-zA-Z]+", "", out)
    # "{" "}" are grouping noise now (sets were compared by _set_members
    # before this fallback); leaving them would make "{-1}" a Python set
    out = out.replace("{", "(").replace("}", ")")
    out = out.replace("^", "**")
    try:
        try:
            e = sympy.sympify(out)
        except Exception:
            e = sympy.parse_expr(out, evaluate=True)
    except Exception:
        return None
    if getattr(e, "free_symbols", None):
        return None
    return e


def math_equal(gold: str, pred: str) -> bool:
    """Numeric + symbolic equivalence of two boxed MATH answers."""
    if not pred:
        return False
    g, p = _norm_math(gold), _norm_math(pred)
    if g == p:
        return True
    gf, pf = _as_float(g), _as_float(p)
    if gf is not None and pf is not None:
        return abs(gf - pf) <= 1e-6 * max(1.0, abs(gf))
    gm, pm = _set_members(g), _set_members(p)
    if gm and pm and sorted(map(_norm_math, gm)) == sorted(map(_norm_math, pm)):
        return True
    # sympy's LaTeX parser glues "0.002 14" into 0.00214 — ambiguous digit
    # spacing must not reach the symbolic path, or distinct answers compare
    # equal ("2 3" == "23").
    if re.search(r"\d\s+\d", g) or re.search(r"\d\s+\d", p):
        return False
    try:
        import sympy
        ge, pe = _sympy_expr(g), _sympy_expr(p)
        if ge is None or pe is None:
            return False
        if sympy.simplify(ge - pe) == 0:
            return True
        n = (ge - pe).evalf()
        return n.is_number and abs(complex(n)) <= 1e-6
    except Exception:
        return False


def phase_math(ctx, config) -> dict:
    from datasets import load_dataset
    args = ctx["args"]
    ds = ctx.setdefault("math_ds", load_dataset(args.math_dataset, split="test"))
    n = scaled(min(len(ds), args.math_n), args.limit_scale)
    tok = ctx["tokenizer"]
    stop_ids = _stop_ids(tok)
    fp = _fp_math(args, n)

    def make(idx):
        row = ds[idx]
        ids = tok(MATH_PROMPT.format(problem=row["problem"]),
                  return_tensors="pt").input_ids
        gen, _, _, _ = bd.generate_greedy(ctx["model"], ids, args.math_max_new,
                                          stop_ids, ctx["device"])
        text = bd.decode_text(tok, gen)
        pred = extract_boxed(text)
        if pred is None:
            nums = bd._NUM_RE.findall(text)
            pred = nums[-1] if nums else None
        ok = math_equal(row["answer"], pred) if pred else False
        it = {"idx": idx, "ok": bool(ok), "gold": str(row["answer"])[:80],
              "pred": (pred or "")[:80]}
        print(f"[math] {config} {idx + 1}/{n} "
              f"{'SOLVED' if ok else 'WRONG'} gold={str(row['answer'])[:32]!r} "
              f"pred={(pred or '')[:32]!r}", flush=True)
        return it

    items = _drive(ctx, config, "math", fp, n, "idx", make,
                   lambda i, it: f"[math] {config} {i + 1}/{n} "
                   f"{'SOLVED' if it['ok'] else 'WRONG'} "
                   f"gold={it['gold'][:32]!r} pred={it['pred'][:32]!r}")
    return _summary("math", {"items": items, "n_target": n})


# ---------------------------------------------------------------------------
# GPQA diamond — official 0-shot CoT, final letter extraction
# ---------------------------------------------------------------------------
GPQA_COT = (
    'What is the correct answer to this question: {question}\n\n'
    'Choices:\n(A) {a}\n(B) {b}\n(C) {c}\n(D) {d}\n'
    'Give step by step reasoning before you answer, and when you\'re ready '
    'to answer, please use the format "The correct answer is (insert answer '
    'here)":\n')


def _letter_of(choice_index: int) -> str:
    return "ABCD"[choice_index]


def _load_gpqa_items(args) -> list[dict]:
    """Rows -> {prompt, gold (letter), gold_text}. Deterministic; no model."""
    from datasets import load_dataset
    fmt = args.gpqa_format

    def _with_config(cfg, split):
        if cfg:
            return load_dataset(args.gpqa_dataset, cfg, split=split)
        return load_dataset(args.gpqa_dataset, split=split)

    def _pick198(dd):
        from datasets import Dataset
        if isinstance(dd, Dataset):  # single-split load comes back flat
            return dd
        for k in sorted(dd):  # gated originals split the csv into train/test
            if len(dd[k]) == 198:
                return dd[k]
        return dd[sorted(dd)[0]]

    if args.gpqa_dataset.lower().startswith("idavidrein"):
        cfg = args.gpqa_config or "gpqa_diamond"
        if args.gpqa_split == "auto":
            ds = _pick198(load_dataset(args.gpqa_dataset, cfg))
        else:
            ds = _with_config(cfg, args.gpqa_split)
    else:
        cfg = args.gpqa_config
        split = args.gpqa_split
        attempts = ((cfg, None) if cfg else (None,))
        last_err = None
        for use_cfg in attempts:
            try:
                if split == "auto":
                    dd = (load_dataset(args.gpqa_dataset, use_cfg) if use_cfg
                          else load_dataset(args.gpqa_dataset))
                    ds = _pick198(dd)
                else:
                    ds = _with_config(use_cfg, split)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
    if len(ds) != 198:
        print(f"[gpqa] note: {args.gpqa_dataset} loaded {len(ds)} rows "
              f"(expected 198 diamond questions)", file=sys.stderr, flush=True)
    cols = set(ds.column_names)
    if fmt == "auto":
        fmt = "lettered" if {"problem", "solution"} <= cols else "original"
    items = []
    if fmt == "lettered":
        for idx, row in enumerate(ds):
            m = re.search(r"\\boxed\{\s*([A-D])\s*\}", row["solution"])
            if not m:
                raise RuntimeError(f"gpqa row {idx}: no boxed letter in solution")
            items.append({"prompt": row["problem"], "gold": m.group(1),
                          "gold_text": ""})
        return items
    # original: build the four options ourselves.  If the release already
    # shuffled them into Answer A..D columns, keep that fixed order; otherwise
    # shuffle Correct+Incorrect with a per-row fixed-seed RNG (same for both
    # configs, but never Correct always-A).
    def _clean(s):
        return str(s).strip().rstrip(".")
    for idx, row in enumerate(ds):
        question = row.get("Question") or row.get("question")
        correct = row.get("Correct Answer") or row.get("correct_answer")
        if correct is None:
            raise RuntimeError(f"gpqa row {idx}: no 'Correct Answer' column: {sorted(cols)}")
        if {"Answer A", "Answer B", "Answer C", "Answer D"} <= cols:
            choices = [_clean(row[f"Answer {L}"]) for L in "ABCD"]
            target = _clean(correct)
            gold_idx = next((i for i, c in enumerate(choices) if c == target), None)
            if gold_idx is None:  # 'Correct Answer' may name a slot, not text
                m = re.fullmatch(r"Answer\s*([A-D])", str(correct).strip())
                gold_idx = "ABCD".index(m.group(1)) if m else None
            if gold_idx is None:
                raise RuntimeError(f"gpqa row {idx}: cannot locate gold choice")
        else:
            wrong = [row.get(f"Incorrect Answer {i}") for i in (1, 2, 3)]
            if any(w is None for w in wrong):
                raise RuntimeError(f"gpqa row {idx}: missing 'Incorrect Answer N': {sorted(cols)}")
            choices = [_clean(correct)] + [_clean(w) for w in wrong]
            rng = random.Random(args.seed + idx)
            order = list(range(4))
            rng.shuffle(order)
            choices = [choices[i] for i in order]
            gold_idx = order.index(0)
        opts = {"a": choices[0], "b": choices[1], "c": choices[2], "d": choices[3]}
        items.append({"prompt": GPQA_COT.format(question=str(question).strip(),
                                                **opts),
                      "gold": _letter_of(gold_idx), "gold_text": correct})
    return items


def extract_letter(text: str) -> str | None:
    for pat in (r"The correct answer is \(?([A-D])\)?",
                r"[Tt]he answer is \(?([A-D])\)?",
                r"\\boxed\{\s*([A-D])\s*\}",
                r"[Aa]nswer:\s*\(?([A-D])\)?"):
        m = re.findall(pat, text)
        if m:
            return m[-1]
    m = re.findall(r"\(([A-D])\)", text)
    return m[-1] if m else None


def phase_gpqa(ctx, config) -> dict:
    args = ctx["args"]
    items_ds = ctx["gpqa_items"]
    n = scaled(len(items_ds), args.limit_scale)
    tok = ctx["tokenizer"]
    stop_ids = _stop_ids(tok)
    fp = _fp_gpqa(args, n)

    def make(idx):
        item = items_ds[idx]
        ids = tok(item["prompt"], return_tensors="pt").input_ids
        gen, _, _, _ = bd.generate_greedy(ctx["model"], ids, args.gpqa_max_new,
                                          stop_ids, ctx["device"])
        text = bd.decode_text(tok, gen)
        letter = extract_letter(text)
        ok = letter == item["gold"]
        it = {"idx": idx, "gold": item["gold"], "pred": letter,
              "ok": bool(ok), "out": text[:160]}
        print(f"[gpqa] {config} {idx + 1}/{n} "
              f"{'CORRECT' if ok else 'WRONG'} gold={item['gold']} "
              f"pred={letter}", flush=True)
        return it

    items = _drive(ctx, config, "gpqa", fp, n, "idx", make,
                   lambda i, it: f"[gpqa] {config} {i + 1}/{n} "
                   f"{'CORRECT' if it['ok'] else 'WRONG'} gold={it['gold']} "
                   f"pred={it['pred']}")
    return _summary("gpqa", {"items": items, "n_target": n})


# ---------------------------------------------------------------------------
# HumanEval+ — EvalPlus adversarial suites, strict sandbox pass@1
# ---------------------------------------------------------------------------
def phase_humanevalplus(ctx, config) -> dict:
    from datasets import load_dataset
    args = ctx["args"]
    ds = ctx.setdefault("heplus_ds",
                        load_dataset(args.humanevalplus_dataset, split="test"))
    n = scaled(min(len(ds), args.humanevalplus_n), args.limit_scale)
    tok = ctx["tokenizer"]
    stop_ids = _stop_ids(tok)
    stops = ("\nclass ", "\ndef ", "\nif __name__", "```", "\n# ")
    fp = _fp_he(args, n)

    def make(idx):
        row = ds[idx]
        ids = tok(row["prompt"], return_tensors="pt").input_ids
        gen, _, _, _ = bd.generate_greedy(ctx["model"], ids,
                                          args.humanevalplus_max_new,
                                          stop_ids, ctx["device"])
        text = bd.decode_text(tok, gen)
        cut = min((text.find(s) for s in stops if text.find(s) != -1), default=-1)
        completion = text if cut == -1 else text[:cut]
        candidate = row["prompt"] + completion
        ok, why = bd._run_sandboxed(candidate, row["test"],
                                    timeout=args.sandbox_timeout)
        it = {"idx": idx, "task_id": row["task_id"], "ok": bool(ok),
              "why": "" if ok else why}
        print(f"[humaneval+] {config} {idx + 1}/{n} {row['task_id']} "
              f"{'PASS' if ok else 'FAIL: ' + why}", flush=True)
        return it

    items = _drive(ctx, config, "humanevalplus", fp, n, "idx", make,
                   lambda i, it: f"[humaneval+] {config} {i + 1}/{n} "
                   f"{it['task_id']} {'PASS' if it['ok'] else 'FAIL: ' + it['why']}")
    return _summary("humanevalplus", {"items": items, "n_target": n})


# ---------------------------------------------------------------------------
# Multi-needle — 4 distinct passcodes hidden in one long haystack
# ---------------------------------------------------------------------------
def _multi_needle_prompt(ctx, rng: random.Random, length: int, count: int):
    tok = ctx["tokenizer"]
    codes = [bd._random_code(rng) for _ in range(count)]
    needles = [f" The secret access code for site-{i + 1} is {codes[i]}. "
               for i in range(count)]
    question = ("\n\nQuestion: The passage above hides 4 secret access codes, "
                "one per site. List all of them, one per line, in site order "
                "(site-1 first). Answer with only the codes.\nAnswer:")
    n_ids = [tok(t, add_special_tokens=False).input_ids for t in needles]
    q_ids = tok(question, add_special_tokens=False).input_ids
    room = length - sum(len(x) for x in n_ids) - len(q_ids)
    filler = bd._filler(ctx, rng, room)
    depths = sorted(rng.sample(range(len(filler)), count))
    ids, prev = [], 0
    for d, nid in zip(depths, n_ids):
        ids += filler[prev:d]
        ids += nid
        prev = d
    ids += filler[prev:]
    ids += q_ids
    return ids, codes


def phase_needles(ctx, config) -> dict:
    args = ctx["args"]
    tok = ctx["tokenizer"]
    length, count = args.needle_context, args.needle_count
    trials = scaled(args.needle_trials, args.limit_scale)
    stop_ids = _stop_ids(tok)
    rng = random.Random(args.seed + length + 7 * count)  # identical for both configs
    fp = _fp_needles(args, trials)
    extra = {"context": length, "count": count}
    prior = _prior_items(ctx, config, "needles", fp, "trial")
    items = []
    for t in range(trials):
        # always build the prompt: the rng sequence must match a fresh run
        ids, codes = _multi_needle_prompt(ctx, rng, length, count)
        if t in prior:
            it = dict(prior[t])
            print(f"[needle] {config} ctx={length} trial={t + 1}/{trials} "
                  f"{sum(it['ok'])}/{count} codes [resume]", flush=True)
        else:
            gen, _, _, _ = bd.generate_greedy(ctx["model"], torch.tensor([ids]),
                                              args.needle_max_new, stop_ids,
                                              ctx["device"])
            text = bd.decode_text(tok, gen)
            oks = [c in text for c in codes]
            hit = all(oks)
            it = {"trial": t, "codes": codes, "ok": oks,
                  "out": text[:240]}
            print(f"[needle] {config} ctx={length} trial={t + 1}/{trials} "
                  f"{'ALL-4 HIT' if hit else 'MISS'} "
                  f"({sum(oks)}/{count} codes) {codes}", flush=True)
            items.append(it)
            _persist(ctx, config, "needles", fp, items, trials, extra)
            continue
        items.append(it)
    return _summary("needles", {"items": items, "n_target": trials, **extra})


# ---------------------------------------------------------------------------
# Table + deltas
# ---------------------------------------------------------------------------
def _delta(d, f):
    if isinstance(d, (int, float)) and isinstance(f, (int, float)):
        return round(f - d, 4)
    return None


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _cell(results, config, phase, key, agg=None):
    s = results.get(config, {}).get(phase)
    if not s:
        return None
    return agg(s[key]) if agg is not None else s.get(key)


def build_table(results: dict) -> str:
    """Side-by-side over whatever phases each config has finished; rows with
    no data yet are omitted, a lone config shows '—' for the missing side."""
    rows = []

    def add(label, phase, key, pct=False, agg=None):
        d = _cell(results, "dense", phase, key, agg)
        f = _cell(results, "full", phase, key, agg)
        if d is None and f is None:
            return
        dd = _delta(d, f)
        s = (lambda v: "—" if v is None else
             (f"{v * 100:.1f}%" if pct else f"{v:.4f}"))
        rows.append((label, s(d), s(f), "—" if dd is None else
                     (f"{dd * 100:+.1f}pp" if pct else f"{dd:+.4g}")))

    add("MATH-500 accuracy", "math", "accuracy", pct=True)
    add("GPQA-diamond accuracy", "gpqa", "accuracy", pct=True)
    add("HumanEval+ pass@1", "humanevalplus", "pass_at_1", pct=True)
    add("Multi-needle all-4 recall @16k", "needles", "all4_recall", pct=True)
    add("Per-code hit rate (avg of 4)", "needles", "per_code_recall",
        pct=True, agg=_mean)

    lines = ["", "| Metric | dense | full | delta (full − dense) |",
             "|---|---:|---:|---:|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return "\n".join(lines)


def _delta_payload(results: dict) -> dict:
    out = {}

    def put(label, phase, key, agg=None):
        dd = _delta(_cell(results, "dense", phase, key, agg),
                    _cell(results, "full", phase, key, agg))
        if dd is not None:
            out[label] = dd

    put("math_accuracy", "math", "accuracy")
    put("gpqa_accuracy", "gpqa", "accuracy")
    put("humanevalplus_pass_at_1", "humanevalplus", "pass_at_1")
    put("needle_all4_recall", "needles", "all4_recall")
    put("needle_per_code_recall_mean", "needles", "per_code_recall", agg=_mean)
    return out


# ---------------------------------------------------------------------------
# Phase registry + recovery from a pre-checkpoint run's log
# ---------------------------------------------------------------------------
PHASE_ORDER = ("math", "gpqa", "humanevalplus", "needles")
PHASE_FNS = {"math": phase_math, "gpqa": phase_gpqa,
             "humanevalplus": phase_humanevalplus, "needles": phase_needles}
PHASE_ALIAS = {p: p for p in PHASE_ORDER}
PHASE_ALIAS.update({"humaneval": "humanevalplus", "humaneval+": "humanevalplus",
                    "needle": "needles", "math-500": "math"})


def _parse_phases(spec: str) -> list[str]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(PHASE_ORDER)
    want = set()
    for tok in (t.strip() for t in spec.split(",")):
        if not tok:
            continue
        if tok == "all":
            return list(PHASE_ORDER)
        name = PHASE_ALIAS.get(tok)
        if name is None:
            raise SystemExit(f"[bench] unknown --phase {tok!r} "
                             "(math,gpqa,humaneval,needles or all)")
        want.add(name)
    return [p for p in PHASE_ORDER if p in want]


def _recover_from_log(path, args, ck, gpqa_items) -> dict:
    """Seed checkpoint entries from an old run's console log (runs predating
    per-item checkpoints).  The log carries each item's verdict — accuracy is
    exact; gold/pred are the log's truncated copies.  Pass the SAME benchmark
    arguments the original run used (they feed the phase fingerprints).
    Needle trials cannot be recovered: per-code hits are not in the log."""
    import ast
    from datasets import load_dataset
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    RE_MATH = re.compile(
        r"\[math\] (\w+) (\d+)/(\d+) (SOLVED|WRONG) gold=(.*?) pred=(.+)$")
    RE_GPQA = re.compile(
        r"\[gpqa\] (\w+) (\d+)/(\d+) (CORRECT|WRONG) gold=(\S+) pred=(\S+)$")
    RE_HE = re.compile(
        r"\[humaneval\+\] (\w+) (\d+)/(\d+) (\S+) (PASS|FAIL)(.*)$")
    got: dict = {}
    totals: dict = {}
    needle_lines = 0
    for line in text.splitlines():
        line = line.strip()
        m = RE_MATH.match(line)
        if m:
            config, i, total, verdict, gold_r, pred_r = m.groups()
            try:
                gold, pred = ast.literal_eval(gold_r), ast.literal_eval(pred_r)
            except Exception:
                continue
            key = (config, "math")
            got.setdefault(key, {})[int(i) - 1] = {
                "idx": int(i) - 1, "ok": verdict == "SOLVED",
                "gold": str(gold)[:80], "pred": str(pred)[:80],
                "recovered": True}
            totals[key] = int(total)
            continue
        m = RE_GPQA.match(line)
        if m:
            config, i, total, verdict, gold, pred = m.groups()
            key = (config, "gpqa")
            got.setdefault(key, {})[int(i) - 1] = {
                "idx": int(i) - 1, "gold": gold,
                "pred": None if pred == "None" else pred,
                "ok": verdict == "CORRECT", "recovered": True}
            totals[key] = int(total)
            continue
        m = RE_HE.match(line)
        if m:
            config, i, total, tid, verdict, why = m.groups()
            key = (config, "humanevalplus")
            got.setdefault(key, {})[int(i) - 1] = {
                "idx": int(i) - 1, "task_id": tid, "ok": verdict == "PASS",
                "why": re.sub(r"^:\s*", "", why), "recovered": True}
            totals[key] = int(total)
            continue
        if line.startswith("[needle]"):
            needle_lines += 1
    ds_math = load_dataset(args.math_dataset, split="test")
    ds_he = load_dataset(args.humanevalplus_dataset, split="test")
    n_math = scaled(min(len(ds_math), args.math_n), args.limit_scale)
    n_he = scaled(min(len(ds_he), args.humanevalplus_n), args.limit_scale)
    n_gpqa = scaled(len(gpqa_items), args.limit_scale) if gpqa_items else None
    fps = {"math": (n_math, _fp_math(args, n_math)),
           "gpqa": ((n_gpqa, _fp_gpqa(args, n_gpqa)) if n_gpqa else (None, None)),
           "humanevalplus": (n_he, _fp_he(args, n_he))}
    if needle_lines:
        print(f"[recover] {needle_lines} needle log lines ignored: per-code "
              "hits are not in the log — needles re-run fresh", flush=True)
    for (config, phase), d in sorted(got.items()):
        n, fp = fps[phase]
        if not n:
            continue
        if totals[(config, phase)] != n or len(d) > n:
            print(f"[recover] {config}/{phase}: log total "
                  f"{totals[(config, phase)]} != target {n} — skipped "
                  "(pass the original run's args)", file=sys.stderr, flush=True)
            continue
        idxs = sorted(d)
        if idxs != list(range(len(idxs))):
            print(f"[recover] {config}/{phase}: non-contiguous progress — "
                  "skipped", file=sys.stderr, flush=True)
            continue
        items = [d[i] for i in idxs]
        e = ck.get(config, {}).get(phase)
        if e and e.get("fp") == fp and len(e.get("items", [])) >= len(items):
            continue  # a real (per-item) checkpoint is already ahead
        ck.setdefault(config, {})[phase] = {"fp": fp, "items": items,
                                            "n_target": n}
        print(f"[recover] {config}/{phase}: seeded {len(items)}/{n} items "
              "from log", flush=True)
    return ck


def write_payload(ctx, meta, requested, configs, t_start) -> dict:
    """Persist everything accumulated so far (checkpoint doubles as the final
    payload once every phase is done)."""
    results = _results_from(ctx["ckpt"])
    payload = {
        "meta": {**meta,
                 "phases_requested": list(requested),
                 "configs": list(configs),
                 "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "wall_s": round(time.time() - t_start, 1)},
        "results": results,
        "delta": _delta_payload(results),
        "progress": ctx["ckpt"],
    }
    out_path = ctx["ckpt_path"]
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[bench] wrote {out_path}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Main — same load/install/adapters sequence as benchmark_downstream.py
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    load_hf_token()  # must precede any datasets/hub network call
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

    # Fail early (before GPU load) on dataset access: gated GPQA, HumanEval+.
    gpqa_items = None
    if not args.skip_gpqa:
        try:
            gpqa_items = _load_gpqa_items(args)
        except Exception as exc:
            print(f"[bench] GPQA load failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            print("[bench] options: accept the gate at "
                  "https://huggingface.co/datasets/Idavidrein/gpqa with the "
                  "token's account, or --gpqa-dataset "
                  "hendrydong/gpqa_diamond_mc --gpqa-format lettered, or "
                  "--skip-gpqa", file=sys.stderr, flush=True)
            return 3
        print(f"[gpqa] {args.gpqa_dataset}: {len(gpqa_items)} items "
              f"(format={args.gpqa_format if args.gpqa_format != 'auto' else 'auto-detected'})",
              flush=True)

    per_layer, manifest = load_init(init_path)
    print(f"[init] {init_path.name}: layers={manifest['layers']} n={manifest['n']} "
          f"rank={manifest['rank']}", flush=True)

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"[gpu] {props.name} {torch.cuda.mem_get_info(0)[1] / bd.BYTES_PER_MIB:.0f} MiB "
          f"total ({torch.cuda.mem_get_info(0)[0] / bd.BYTES_PER_MIB:.0f} MiB free)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    filler = ppl.build_or_load_wikitext_test(args, tokenizer)  # eval-only stream
    model = ppl.load_model(args)
    ppl.assert_quantized(model, int(manifest["layers"][0]))
    model.eval()

    blocks, _stats = ppl.install_adapter(model, per_layer, manifest)
    ameta = ppl.load_adapters(
        adapters_path, blocks,
        {"n": manifest["n"], "rank": manifest["rank"],
         "checkpoint": str(args.checkpoint), "seq": args.needle_context})
    print(f"[adapters] step={ameta.get('step')} from {adapters_path}", flush=True)

    ctx = {"model": model, "tokenizer": tokenizer, "args": args,
           "device": device, "filler_stream": filler.to(device),
           "gpqa_items": gpqa_items}
    ctx["ckpt_path"] = Path(args.out)
    ctx["ckpt_path"].parent.mkdir(parents=True, exist_ok=True)
    ctx["ckpt"] = {} if args.restart else load_ckpt(ctx["ckpt_path"])
    if args.recover_log:
        ctx["ckpt"] = _recover_from_log(args.recover_log, args, ctx["ckpt"],
                                        gpqa_items)
        save_ckpt(ctx["ckpt_path"], ctx["ckpt"])

    want = _parse_phases(args.phase)
    if args.skip_gpqa and "gpqa" in want:
        print("[bench] --skip-gpqa drops gpqa from the requested phases",
              file=sys.stderr, flush=True)
        want = [p for p in want if p != "gpqa"]
    configs = CONFIGS if args.config == "both" else (args.config,)
    meta = {
        "checkpoint": str(args.checkpoint),
        "adapters": str(adapters_path),
        "adapters_step": ameta.get("step"),
        "init": str(init_path),
        "seed": args.seed,
        "git": bd._git_sha(),
        "gpu": props.name,
        "torch": torch.__version__,
        "decoding": "greedy (argmax, temperature=0)",
        "recovered_from_log": bool(args.recover_log),
        "datasets": {
            "math": args.math_dataset,
            "gpqa": args.gpqa_dataset if not args.skip_gpqa else None,
            "gpqa_format": args.gpqa_format,
            "humanevalplus": args.humanevalplus_dataset,
            "needle_context": args.needle_context,
            "needle_count": args.needle_count,
        },
    }
    t_start = time.time()
    for name in want:
        # phase-first: dense + full back to back, so every benchmark run
        # ends with its own comparison table printed
        for config in configs:
            bd.set_config(ctx, config)
            print(f"[bench] ===== {config} / {name} =====", flush=True)
            PHASE_FNS[name](ctx, config)
            torch.cuda.empty_cache()
        results = write_payload(ctx, meta, want, configs, t_start)
        print(build_table(results), flush=True)
    if not want:  # --recover-log with --phase none-style bookkeeping run
        results = write_payload(ctx, meta, want, configs, t_start)
        print(build_table(results), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
