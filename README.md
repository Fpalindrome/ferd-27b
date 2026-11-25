# No Router, No Loss: Second-Order Observation MoE on Qwen3.8-27B

This repository builds a router-free Mixture-of-Experts by upcycling the dense
[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) checkpoint: the 16
full-attention MLP layers (3, 7, …, 63) each became a top-2-of-8 LoRA expert
block that self-selects by observing each other's observations — no router
module, no auxiliary loss, nothing that dispatches tokens. 180.6 M trainable
parameters sit on a frozen NF4 trunk (16.2 GB) that fits one RTX 3090. After a
500-step run, perplexity improved against the dense bypass (WikiText-2
−0.8241) while routing stayed balanced by itself — with zero auxiliary loss
spent on keeping the experts honest.

## The puzzle

The standard sparse MoE is a learned router: a small network scores each token
and hands it to the top-k experts. That dispatch is paid for with auxiliary
losses — load-balancing terms that keep utilization flat while fighting the
model's own gradient — plus machinery that has to be trained, tuned and
shipped. Most newer variants move knobs on this recipe: better routers,
finer-grained experts, cheaper balancing objectives.

This experiment takes a different route, motivated by Luhmann's second-order
observation: systems in which observers observe observing. Selection there is
not a judge reading the token; it is each expert's mode of distinguishing
becoming visible to every other. If experts can perceive each other's
perceiving, a competent committee can self-assemble: a token is processed by
the two experts whose stances are least redundant with one another. There is
no dispatcher, therefore nothing to learn and nothing to balance. The open
question this repo answers: does self-selection hold up in a language model?

## The mechanics

At each of the 16 wrapped layers, the block adds a small observation economy
(architecture doc has the tensor-by-tensor story):

1. **First-order observation.** Each expert owns a learned 64-dim observer;
   stance `s_i = x·O_i`, L2-normalized, is *how* expert i distinguishes the
   current token.
2. **Second-order observation.** The stances pass through one attention
   operation over the 8 slots: `Q = s·W_q`, `K = [s ‖ struct_e]·W_k`, with
   `W_q`/`W_k` fixed random features and structural keys frozen from SVD
   init. Attention now runs *between* observations; the score is the row-mean
   of that matrix.
3. **Priors.** Three memory terms are subtracted from the score: a
   popularity prior from the learned N×N relational memory (unit-max
   renormalized), a win-rate EMA, and a causal token fatigue `F_t` — the
   decayed cumsum of wins inside this very sequence, normalized
   `F_t/(1 + mean F_t)` so fatigue cannot dominate the logits as the
   sequence grows.
4. **Greedy stance-repulsion top-2.** Two passes (pass 1 seeds fatigue, pass
   2 is final); each pick penalizes cosine redundancy with already-selected
   stances; deterministic lowest-index tie-break.
5. **Straight-through estimator.** `w = votes_hard + (votes_soft −
   votes_soft.detach())` — hard routing forward, soft gradient backward, so
   all eight experts keep learning while losing.
6. **Expert deltas.** LoRA deltas around the frozen trunk's gate/up/down
   projections inside the SwiGLU; the output is `y_dense + Σ w_i·(y_i −
   y_dense)`, and `set_dense_only(True)` bypasses every delta — bit-identical
   to the stock model.

Per layer: 11 284 992 parameters; ×16 layers = 180.6 M (688.8 MiB fp32),
0.67 % of 27 B.

![Expert utilization matrix across the 16 upcycled layers](docs/assets/util_matrix.png)

*Expert utilization across layers — selection diversity, not collapse.*

## The proof

Acceptance run `eval-t3` (seq 2048, seed 20261120), all gates PASS:

| Gate | Value | Condition |
|---|---:|---|
| WikiText-2 PPL, full − dense | −0.8241 (6.2194 vs 7.0435) | no worse than 0.15 |
| C4 PPL, full − dense | −0.0713 (11.5442 vs 11.6155) | no worse than 0.15 |
| Routing entropy `h_mean` (last 100 steps) | 0.9198 | ≥ 0.85 |
| Max expert share | 0.2305 | ≤ 0.5 |
| Mean pairwise stance cosine | 0.1479 | ≤ 0.3 |
| Determinism | identical ΣNLL across passes | bitwise |

At the 500-step checkpoint, a head-to-head on generation-heavy tasks
(`scripts/benchmark_downstream.py`):

| Metric | dense | full | delta |
|---|---:|---:|---:|
| GSM8K accuracy | 95.0% | 94.0% | −1.0 pp |
| HumanEval pass@1 | 98.0% | 100.0% | +2.0 pp |
| NIAH exact match @2048/4096/8192 | 100.0% | 100.0% | 0 |
| Code copy exact @2048/4096/8192 | 100.0% | 100.0% | 0 |
| Prefill tok/s | 840.31 | 550.39 | −289.92 |
| Decode tok/s | 7.85 | 4.87 | −2.98 |
| Peak VRAM MiB | 18165.3 | 18337.0 | +171.7 |

Read it honestly: at 500 steps the adapters are quality-neutral to
slightly-positive — the GSM8K/HumanEval shifts sit inside the sampling noise
of 100/50 problems — and NIAH plus exact copy are saturated at 100% for both
configs, proving no regression rather than any gain. The cost is real:
−34% prefill, −38% decode, +172 MiB peak. What this experiment buys at 500
steps is the *mechanism*, not a free lunch: the routing economy is paid for
in compute, not in auxiliary loss — and perplexity improved without anyone
being penalized into balance.

![Relational memory R between expert stances at eval: structurally zero (training-only state)](docs/assets/rel_mem.png)

*The N×N relational memory between expert stances at eval time — structurally
zero by construction (R is autopoietic state: reset before every pass, never
written by an `eval()` forward, absent from `adapters.pt`), which is why
`util_matrix.png` carries the routing evidence.*

82 CPU tests pass (`python -m pytest -q`), and the `full` config is
bit-identical across repeated eval passes: autopoietic state updates only
during training, never under `model.eval()`.

## Run it yourself

Prerequisites from the design spec: one RTX 3090 (24 GB), 64 GB DDR5,
Windows, Python 3.11. Install `pip install -e ".[dev]"`, then (never two
targets at once):

```
make free-check   # nvidia-smi gate: expect ~22000 MiB free before anything
make smoke        # 5-step smoke, ~20–40 min incl. first-time model paging
make eval-func    # functional matrix on smoke adapters: baseline PPL recorded,
                  # determinism PASS, heatmaps written (specialization gates are
                  # expected RED at 5 steps)
make train50      # 50-step acceptance training, ~1–2 h
make eval-t3      # full matrix + specialization gates; exit 0 == ALL GATES PASS
```

`train500` is the long run (≈10× train50 wall time) that produced the numbers
above. Full step-by-step recipes and OOM fallbacks:
[GPU runbook](docs/superpowers/plans/2026-11-21-gpu-runbook.md). Everything
lands in `runs/`, which is gitignored — but keep it: the logs are the resume
evidence.

## Docs map

- [Design spec](docs/superpowers/specs/2026-11-20-second-order-moe-upcycling-design.md) — theory, gates, acceptance criteria
- [Implementation plan](docs/superpowers/plans/2026-11-20-second-order-moe-upcycling.md) — the 9 tasks that built it
- [Architecture vs base Qwen3.8-27B](docs/architecture-vs-base-qwen38-27b.md) — what is frozen, what is added, per-layer state
- [GPU runbook](docs/superpowers/plans/2026-11-21-gpu-runbook.md) — make-target recipes, OOM recovery
- [Base checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B) — Qwen3.8-27B, used as-is (NF4)

## License

Apache-2.0, see [LICENSE](LICENSE) — the same license as the base model.
