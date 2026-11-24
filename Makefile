# GPU run targets — second-order MoE upcycling plan (single RTX 3090).
# PREREQ: free the GPU first (quit/unload the Strata engine model), then
#   free-check (nvidia-smi block in the runbook) must show >= ~22000 MiB free. Never run two targets at once.
# Logs land in runs/ (gitignored) — KEEP them, they are the resume evidence.
# If GNU make is unavailable (it is not on PATH here), run the PowerShell blocks in
# docs/superpowers/plans/2026-11-21-gpu-runbook.md — identical recipes, 1:1 by step.

PY    := python
TRAIN := scripts/train_qwen38_3090.py
EVAL  := scripts/eval_ppl_qwen38.py
# eval exits 2 without a checkpoint (runs/checkpoint/qwen38_fp4 does not exist here);
# override with `make eval-t3 CKPT=/path/or/repo`
CKPT  ?= Qwen/Qwen3.8-27B

.PHONY: free-check smoke eval-func train50 eval-t3 train500 stats smoke-stats

free-check:
	nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv

# 1) 5-step smoke (~20-40 min incl. first-time model paging)
smoke:
	mkdir -p runs/train
	$(PY) -u $(TRAIN) --steps 5 > runs/train/smoke.log 2>&1
	@echo DONE smoke -> runs/train/smoke.log  && make stats

# 2) Functional eval matrix on the smoke adapters (specialization gates are
#    EXPECTED RED at 5 steps; we need: baseline PPL recorded, DETERMINISM PASS,
#    heatmaps written, exit code only checked for baseline,dense pass).
#    NOTE: needs scripts/eval_ppl_qwen38.py (Task 9) committed.
eval-func:
	mkdir -p runs/eval
	$(PY) -u $(EVAL) --checkpoint $(CKPT) --configs baseline,dense --seq 2048 > runs/eval/eval_basedense.log 2>&1
	@echo DONE baseline+dense -> runs/eval/eval_basedense.log
	$(PY) -u $(EVAL) --checkpoint $(CKPT) --configs full --seq 2048 > runs/eval/eval_full_smoke.log 2>&1 || true
	@echo DONE full(smoke) -> runs/eval/eval_full_smoke.log  (nonzero exit EXPECTED at 5 steps)

# 3) T3 acceptance training run, 50 steps (~1-2 h). Overwrites log.jsonl/adapters.pt.
train50:
	mkdir -p runs/train
	$(PY) -u $(TRAIN) --steps 50 > runs/train/train50.log 2>&1
	@echo DONE train50 -> runs/train/train50.log  && make stats

# 4) T3 full matrix + specialization gates. Exit 0 == ALL GATES PASS.
eval-t3:
	mkdir -p runs/eval
	$(PY) -u $(EVAL) --checkpoint $(CKPT) --configs baseline,dense,full --seq 2048 --train-log runs/train/log.jsonl > runs/eval/eval_t3.log 2>&1
	@echo DONE eval-t3 -> runs/eval/eval_t3.log + runs/eval/summary.json  \(pass/fail verdicts are in summary.json\)

# 5) NOT YET AUTHORIZED (ledger R3): only after controller review of the
#    50-step gates. ~10x train50 wall time.
train500:
	mkdir -p runs/train
	$(PY) -u $(TRAIN) --steps 500 > runs/train/train500.log 2>&1
	@echo DONE train500 -> runs/train/train500.log  && make stats

stats:
	$(PY) -c "import json;L=[json.loads(l) for l in open('runs/train/log.jsonl')];S=[x for x in L if 'peak_MiB' in x];print('steps',len(S),'| skipped',len(L)-len(S),'| peak_MiB',max((x['peak_MiB'] for x in S),default=None),'| loss',(round(S[0]['loss'],4) if S else None),'->',(round(S[-1]['loss'],4) if S else None))"

smoke-stats:
	@tail -n 12 runs/train/smoke.log
