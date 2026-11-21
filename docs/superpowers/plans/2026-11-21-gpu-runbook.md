# GPU Execution Runbook + Session State — Second-Order MoE Upcycling

Status doc for manual GPU execution and session resume. Companion: `Makefile` (repo root).
Session state as of 2026-11-21. Ledger: `.superpowers/sdd/2026-11-20-second-order-moe-upcycling/progress.md`.

## Why manual

The session's own inference engine (`strata.exe`) holds ~22.3 GiB of the single RTX 3090;
the NF4 Qwen3.8-27B trunk needs ~16.2 GiB + activations. Smoke and session cannot share
the GPU. Ruling R10 (user): user runs the GPU sequence manually; SDD session resumes after.

## State snapshot (branch `feat/second-order-moe`)

| Task | State |
|---|---|
| 1 autopoietic core | complete (reviewed) |
| 2 fatigue/STE routing | complete (reviewed) |
| 3 MoE block | complete (reviewed, fix round 1) |
| 4 installer | complete, commit `7a8697a` (reviewed) |
| 5 svd_init module | complete, commit `3f43c91` (reviewed) |
| 6 SVD artifact script + artifacts | complete, commit `d06850d` (reviewed) |
| 7 diagnostics | complete, commit `9996cea` (reviewed) |
| 8 train script | script COMPLETE, commit `47b32a8` — **GPU smoke pending (this runbook)** |
| 8 review | dispatch after smoke or in parallel (script-level) |
| 9 eval script + matrix | not started (script CPU-buildable; matrix = this runbook steps 2/4) |
| final whole-branch review | pending |

Suite: `python -m pytest -q` → **75 passed** (CPU ~2 s). Init artifacts on disk:
`runs/init/init_N8_r16.safetensors` (528 MiB, verified) + manifest + report.

## GPU sequence (run in order, one at a time)

Prereq every step: `make free-check` → ≥ ~22000 MiB free (Strata engine quit/unloaded).
Windows note: use the Makefile redirects as-is (direct `>`, no `tee` — tee previously
caused `paging file too small` os-error-1455).

1. `make smoke` — 5-step smoke. Success: exit 0, stdout guards PASS,
   `runs/train/log.jsonl` has 5 lines, `runs/train/adapters.pt` exists,
   `make stats` shows `peak_MiB < 22500` and finite losses. Script auto-retries once
   at `--seq 512` on OOM (legitimate fallback — just note which seq in resume report).
2. `make eval-func` — functional matrix on smoke adapters. Requires Task 9 committed
   (controller will tell you at resume if not yet). Expect: baseline PPL recorded,
   `DETERMINISM PASS` in eval log, `runs/eval/util_layer*.png` + `rel_mem.png`;
   specialization gates legitimately red at 5 steps.
3. `make train50` — T3 acceptance training (50 steps). `make stats` after: 50 steps,
   losses finite/decreasing-ish, peak < 22500 MiB.
4. `make eval-t3` — full matrix + gates (`runs/eval/summary.json`, exit 0 = all pass).
5. `make train500` — **DO NOT run** until the controller reviews 50-step gates and the
   user approves (ledger ruling R3; ~10× train50 wall time).

On any hard failure: keep the log file, continue only to the next independent step if
safe (e.g., smoke OOM does not block resume). Nothing here needs pasting into chat —
the session reads logs/artifacts from disk on resume.

## Resume protocol

Start a new session in this repo and say: **"continue SDD, read the runbook + ledger"**.
The controller will read this file + the ledger + `runs/**/` logs, close Task 8 smoke
acceptance, and dispatch Task 9 (or its review/finish stages) accordingly.

## Contract bits for scripts/agents (unchanged)

- Env line before torch import: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`setdefault`).
- adapters.pt = manifest + 10 tensors/layer (observers, W_q, W_k, lora_*, struct_e);
  autopoietic buffers never saved (`ema_win`, `rel_mem`, `diag_win_counts`, `last_mask`, shadows).
- Eval order: baseline(uninstalled) → install → dense → adapters+full;
  `set_autopoietic_reset()` + `torch.manual_seed(20261120)` before each pass; determinism = fp64 NLL `==`.
