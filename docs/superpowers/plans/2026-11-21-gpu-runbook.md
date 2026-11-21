# GPU Execution Runbook + Session State — Second-Order MoE Upcycling

Status doc for manual GPU execution and session resume. Companion: `Makefile` (repo root).
Session state as of 2026-11-21. Ledger: `.superpowers/sdd/2026-11-20-second-order-moe-upcycling/progress.md`.

## Why manual

The session's own inference engine (`strata.exe`) holds ~22.3 GiB of the single RTX 3090;
the NF4 Qwen3.8-27B trunk needs ~16.2 GiB + activations. Smoke and session cannot share
the GPU. Ruling R10 (user): user runs the GPU sequence manually; SDD session resumes after.

## State snapshot (branch `feat/second-order-moe`, as of commit `ab4fb01`)

All code tasks complete, reviewed, and the whole branch passed the final review
(APPROVE, `34175df..ab4fb01`, ruling R11 fix round included). Suite:
`python -m pytest -q` → **77 passed** (CPU ~2 s). Init artifacts on disk:
`runs/init/init_N8_r16.safetensors` (528 MiB, verified) + manifest + report.
What remains is exactly this runbook's GPU sequence, then the ledger R3
500-step decision.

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

   Success: exit 0, stdout guards PASS, `runs/train/log.jsonl` has 5 lines,
   `runs/train/adapters.pt` exists, the stats line shows `peak_MiB < 22500`
   and finite losses. The script auto-retries once at `--seq 512` on OOM
   (legitimate fallback — just note which seq in the resume report). The
   wikitext cache on disk is prebuilt: cache load should read `0.0 s`.

2. `eval-func` — functional matrix on the smoke adapters.

   ```powershell
   mkdir runs\eval -Force | Out-Null
   python -u scripts\eval_ppl_qwen38.py --configs baseline,dense --seq 2048 > runs\eval\eval_basedense.log 2>&1
   python -u scripts\eval_ppl_qwen38.py --configs full --seq 2048 > runs\eval\eval_full_smoke.log 2>&1
   ```

   Expect: baseline PPL recorded, `DETERMINISM PASS` in the eval log,
   `runs/eval/util_layer*.png` + `rel_mem.png`. The second command's nonzero
   exit is **expected** at 5 steps — specialization gates are legitimately
   red; do not treat as failure.

3. `train50` — T3 acceptance training (50 steps, ~1–2 h; overwrites
   `log.jsonl`/`adapters.pt`).

   ```powershell
   python -u scripts\train_qwen38_3090.py --steps 50 > runs\train\train50.log 2>&1
   python -c "import json;L=[json.loads(l) for l in open('runs/train/log.jsonl')];S=[x for x in L if 'peak_MiB' in x];print('steps',len(S),'| skipped',len(L)-len(S),'| peak_MiB',max((x['peak_MiB'] for x in S),default=None),'| loss',(round(S[0]['loss'],4) if S else None),'->',(round(S[-1]['loss'],4) if S else None))"
   ```

   Stats must show 50 steps, finite losses, peak < 22500 MiB.

4. `eval-t3` — full matrix + specialization gates.

   ```powershell
   python -u scripts\eval_ppl_qwen38.py --configs baseline,dense,full --seq 2048 --train-log runs/train/log.jsonl > runs\eval\eval_t3.log 2>&1
   "exit: $LASTEXITCODE"
   ```

   Exit 0 = all gates pass; per-gate verdicts in `runs/eval/summary.json`.
   Exit 3 means OOM-handling already retried at the fallback seq (check the
   log tail for the `[oom]` line).

5. `train500` — **DO NOT run** until the controller reviews the 50-step gates
   and the user approves (ledger ruling R3; ~10× train50 wall time):
   `python -u scripts\train_qwen38_3090.py --steps 500 > runs\train\train500.log 2>&1`
   then the stats line from step 3.

On any hard failure: keep the log file, continue only to the next independent step if
safe (e.g., smoke OOM does not block resume). Nothing here needs pasting into chat —
the session reads logs/artifacts from disk on resume.

## Resume protocol

Start (or resume) a session in this repo and say: **"continue SDD, read the
runbook + ledger"**. The controller will read this file + the ledger +
`runs/**/` logs (`smoke.log`, `log.jsonl`, `eval_basedense.log`,
`eval_full_smoke.log`, `eval_t3.log`, `summary.json`, PNGs), close the
smoke/T3 GPU acceptance, review the 50-step gates, and bring the ledger R3
500-step ask. Then the branch-finish decision (merge/PR/keep) is still open —
see the session or the ledger.

## Contract bits for scripts/agents (unchanged)

- Env line before torch import: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`setdefault`).
- adapters.pt = manifest + 10 tensors/layer (observers, W_q, W_k, lora_*, struct_e);
  autopoietic buffers never saved (`ema_win`, `rel_mem`, `diag_win_counts`, `last_mask`, shadows).
- Eval order: baseline(uninstalled) → install → dense → adapters+full;
  `set_autopoietic_reset()` + `torch.manual_seed(20261120)` before each pass; determinism = fp64 NLL `==`.
