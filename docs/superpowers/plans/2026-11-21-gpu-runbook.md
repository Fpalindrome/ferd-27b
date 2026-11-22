# GPU Execution Runbook + Session State — Second-Order MoE Upcycling

Status doc for manual GPU execution and session resume. Companion: `Makefile` (repo root).
Session state as of 2026-11-21. Ledger: `.superpowers/sdd/2026-11-20-second-order-moe-upcycling/progress.md`.

## Why manual

The session's own inference engine (`strata.exe`) holds ~22.3 GiB of the single RTX 3090;
the NF4 Qwen3.8-27B trunk needs ~16.2 GiB + activations. Smoke and session cannot share
the GPU. Ruling R10 (user): user runs the GPU sequence manually; SDD session resumes after.

## State snapshot (branch `feat/second-order-moe`, as of commit `995e7c6`, 2026-11-22)

GPU acceptance steps 1–4 **done and green**: smoke PASS; `train50` definitive run
(git `8d8cc0d`, 10:41→12:59, 50/50 steps, final loss **1.9968**) archived in
`runs/train-50/`; `eval-t3` PASS — determinism bitwise, PPL **improves** over
baseline/dense (7.0435→6.5188 wikitext2, 11.6155→11.5709 c4), H 0.89,
max_share 0.2559, spec-mean stance cosine 0.048 (ledger ruling: 8/8). Evidence
archived `runs/eval/` (+copy `runs/eval-50/`). Suite: `python -m pytest -q` →
**82 passed**. What remains: the step-5 training run below (R3 approved by user
2026-11-22: "I'll run it") + post-run eval, then branch-finish decision.

**New defaults now active for any training run** (commit `d8dc35b`):
`--c4-mix-tokens 2500000` (WikiText-2 train docs 50/50-interleaved with a
one-time C4 **train**-split stream — validation split is never read; first run
pays ~tens of minutes of network streaming before step 0, then cached to
`runs/data/wikitext2_c4_train_1024.pt`) and `--observer-ortho 0.01`
(differentiable penalty on observer pairwise cosine — targets the L51
watch item; watch `cos_mean` in `log.jsonl`). `scripts/eval_ppl_qwen38.py`
also carries the slice_window double-shift fix (`995e7c6`): all PPL numbers
from now on are properly aligned.

## GPU sequence (run in order, one at a time)

Commands are **PowerShell** (there is no `make` on this machine). The root
`Makefile` carries the identical recipes for Git Bash users — target names map
1:1 to the numbered steps below. Run from the repo root
(`C:\Users\fredn\Documents\GitHub\ferd-llm`). Use the direct `>` redirects as
written — never `tee` (it previously caused `paging file too small`,
os-error-1455). PowerShell 5.1 writes `*.log` captures as UTF-16; that only
affects the capture files, the scripts' own UTF-8 artifacts
(`log.jsonl`, `summary.json`, PNGs) are unaffected and are what the session
reads back.

Prereq before **every** step (target `free-check`) — need ≥ ~22000 MiB free,
i.e. Strata engine quit/unloaded; the session's `strata.exe` must not hold the
GPU:

```powershell
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
```

1. `smoke` — 5-step smoke (≈20–40 min incl. first-time model paging).

   ```powershell
   mkdir runs\train -Force | Out-Null
   python -u scripts\train_qwen38_3090.py --steps 5 > runs\train\smoke.log 2>&1
   python -c "import json;L=[json.loads(l) for l in open('runs/train/log.jsonl')];S=[x for x in L if 'peak_MiB' in x];print('steps',len(S),'| skipped',len(L)-len(S),'| peak_MiB',max((x['peak_MiB'] for x in S),default=None),'| loss',(round(S[0]['loss'],4) if S else None),'->',(round(S[-1]['loss'],4) if S else None))"
   Get-Content runs\train\smoke.log -Tail 12
   ```

   Success: exit 0, stdout guards PASS, `runs/train/log.jsonl` has 5 step
   lines (interrupted attempts append — duplicates from an aborted run are
   expected, the train50 archive step removes them),
   `runs/train/adapters.pt` exists, the stats line shows `peak_MiB < 22500`
   and finite losses. The script auto-retries once at `--seq 512` on OOM
   (legitimate fallback — just note which seq in the resume report). The
   wikitext cache on disk is prebuilt: cache load should read `0.0 s`.

2. `eval-func` — functional matrix on the smoke adapters.

   ```powershell
   mkdir runs\eval -Force | Out-Null
   python -u scripts\eval_ppl_qwen38.py --checkpoint Qwen/Qwen3.8-27B `
     --configs baseline,dense --seq 2048 > runs\eval\eval_basedense.log 2>&1
   python -u scripts\eval_ppl_qwen38.py --checkpoint Qwen/Qwen3.8-27B `
     --configs full --seq 2048 > runs\eval\eval_full_smoke.log 2>&1
   ```

   Paste safety: keep every `> target.log` on one physical line (a hard
   newline right after `>` is a parse error that aborts the whole paste);
   long argument lists continue with a backtick **before** the redirect.

   `--checkpoint` is mandatory for the eval script (defaults to
   `runs/checkpoint/qwen38_fp4`/`QWEN38_CHECKPOINT`, which do not exist here);
   without it you get exit 2 `[eval] no checkpoint: ...`. Same hub id the
   train script loads.

   Expect: baseline PPL recorded, `DETERMINISM PASS` in the eval log,
   `runs/eval/util_layer*.png` + `rel_mem.png`. The second command's nonzero
   exit is **expected** at 5 steps — specialization gates are legitimately
   red; do not treat as failure.

3. `train50` — T3 acceptance training (50 steps, ≈50–90 min at the smoke’s
   ~150 tok/s; **fresh** `runs/train` — `log.jsonl` is append-mode, so
   interrupted or earlier runs must be archived first or the gates read a
   polluted window; `adapters.pt` is overwritten regardless).

   ```powershell
   Remove-Item runs\train-smoke -Recurse -Force -EA SilentlyContinue
   Move-Item runs\train runs\train-smoke
   mkdir runs\train -Force | Out-Null
   python -u scripts\train_qwen38_3090.py --steps 50 > runs\train\train50.log 2>&1
   python -c "import json;L=[json.loads(l) for l in open('runs/train/log.jsonl')];S=[x for x in L if 'peak_MiB' in x];print('steps',len(S),'| skipped',len(L)-len(S),'| peak_MiB',max((x['peak_MiB'] for x in S),default=None),'| loss',(round(S[0]['loss'],4) if S else None),'->',(round(S[-1]['loss'],4) if S else None))"
   ```

   Stats must show **exactly 50** steps (more = `Move-Item` didn't run and
   smoke lines polluted the log — archive and re-run), finite losses, peak
   < 22500 MiB (smoke measured 22689 allocated / 23432 reserved — within the
   24576 MiB card, accepted; the margin note is informational).

4. `eval-t3` — full matrix + specialization gates.

   ```powershell
   python -u scripts\eval_ppl_qwen38.py --checkpoint Qwen/Qwen3.8-27B `
     --configs baseline,dense,full --seq 2048 `
     --train-log runs/train/log.jsonl > runs\eval\eval_t3.log 2>&1
   echo "exit: $LASTEXITCODE"
   ```

   Exit 0 = all gates pass; per-gate verdicts in `runs/eval/summary.json`.
   Exit 3 means OOM-handling already retried at the fallback seq (check the
   log tail for the `[oom]` line).

5. `train500` — **approved 2026-11-22 (R3)**; user runs. Measured rate from
   `train-50`: **2.76 min/step** → 500 steps ≈ **23 h** (+ model load, + the
   one-time C4 stream before step 0). `runs\train` is already empty (staged
   15:44). A 50-step control (~2.5 h, identical command with `--steps 50`) is
   a cheap A/B vs `runs/train-50` before the long burn — user's pick.

   ```powershell
   Move-Item runs\eval runs\eval-t3 -EA SilentlyContinue
   mkdir runs\train -Force | Out-Null
   python -u scripts\train_qwen38_3090.py --steps 500 > runs\train\train500.log 2>&1
   echo "exit: $LASTEXITCODE"
   ```

   Expect before step 0: `[data] ...` lines streaming C4 (progress every
   250k tokens) then `wikitext2_c4_train_1024.pt` written — later runs skip
   straight to load. Then the stats line from step 3 (expect exactly **500**
   steps). In-run watch: `cos_mean` should stay near/below the `train-50`
   final-window level (mean 0.048, worst step 0.106).

6. Post-run eval — same command as step 4 into a fresh dir:

   ```powershell
   mkdir runs\eval -Force | Out-Null
   python -u scripts\eval_ppl_qwen38.py --checkpoint Qwen/Qwen3.8-27B `
     --configs baseline,dense,full --seq 2048 `
     --train-log runs/train/log.jsonl > runs\eval\eval_full.log 2>&1
   echo "exit: $LASTEXITCODE"
   ```

   Gate reading (ledger ruling): the script's `stance_cos` gate uses the
   **worst probe layer** (stricter than spec). Exit 1 citing only
   `stance_cos` is *not* automatically a failure — the spec gate is the
   **mean** (train-log `cos_mean` + probe per-layer mean in
   `summary.json["probe"]["stance_cosine"]`). The watch value is the
   former worst layer **L51 = 0.383** (train-50): if the penalty moved it
   ≤ 0.30, full pass; report the table either way, controller adjudicates.

On any hard failure: keep the log file, continue only to the next independent step if
safe (e.g., smoke OOM does not block resume). Nothing here needs pasting into chat —
the session reads logs/artifacts from disk on resume.

## Resume protocol

Start (or resume) a session in this repo and say: **"continue SDD, read the
runbook + ledger"**. The controller will read this file + the ledger +
`runs/**/` logs (`log.jsonl` under `train-50/` or `train/`, `eval_full.log`,
`summary.json`, PNGs), adjudicate the post-run gates (incl. the L51 watch
item), then bring the branch-finish decision (merge/PR/keep).

## Contract bits for scripts/agents (unchanged)

- Env line before torch import: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`setdefault`).
- adapters.pt = manifest + 10 tensors/layer (observers, W_q, W_k, lora_*, struct_e);
  autopoietic buffers never saved (`ema_win`, `rel_mem`, `diag_win_counts`, `last_mask`, shadows).
- Eval order: baseline(uninstalled) → install → dense → adapters+full;
  `set_autopoietic_reset()` + `torch.manual_seed(20261120)` before each pass; determinism = fp64 NLL `==`.
