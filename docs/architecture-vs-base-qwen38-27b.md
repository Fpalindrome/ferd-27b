# Architecture: ferd-moe upcycled Qwen3.8-27B vs. base Qwen3.8-27B

Companion to `docs/superpowers/specs/2026-11-20-second-order-moe-upcycling-design.md`
(the normative design) and `docs/superpowers/plans/2026-11-21-gpu-runbook.md` (the
run recipe). Numbers below are measured on this repo's `runs/` artifacts
(train500, `runs/train/adapters.pt`, step 500, seed 20261120).

## 1. What the base model is

`Qwen/Qwen3.8-27B` as loaded by `AutoModelForCausalLM` (transformers 5.23):

| Property | Value |
|---|---|
| Loaded class | `Qwen3_5ForCausalLM` (text-only; the checkpoint is a VLM `Qwen3_5ForConditionalGeneration` — vision tower + 1 MTP layer are never instantiated) |
| Decoder layers | 64 — 16 full-attention (`full_attention_interval=4`, indices `[3,7,…,63]`) + 48 Gated DeltaNet (GDN) linear-attention |
| hidden / intermediate / vocab | 5120 / 17408 / 248 320 |
| MLP per layer | SwiGLU `gate_proj`/`up_proj`/`down_proj`, no bias |
| Storage | bf16 ≈ 54 GB; **NF4 (bnb, double-quant, bf16 compute) = 16.2 GB** — the only thing that fits a 3090 |

## 2. What the upcycle changes — and what it does not

**Everything in the base model is kept and frozen.** The trunk (all 64 layers'
attention, GDN, norms, embeddings, `lm_head`) and all 64 dense MLPs stay
bit-identical to the checkpoint. The change is purely **additive**, at exactly
the 16 full-attention layers' `mlp` slots:

```
base:   x ──► mlp (dense SwiGLU) ──► y
ours:   x ──► mlp (dense SwiGLU, frozen) ──► y_dense
        └──► SecondOrderUpcycledMoeBlock: y = y_dense + Σ_{i∈top-2} w_i·ΔM_i(x)
```

`ferd_moe.install_second_order_qwen` wraps `model.model.layers[L].mlp` in a
`SecondOrderUpcycledMoeBlock` that *owns* the trunk as a child module
(`block.trunk`), never modifies it, and is idempotent. `set_dense_only(True)`
bypasses every delta → bit-identical to the stock model (the `dense` config).

### 2.1 Added state per upcycled layer (N=8 experts, r=16, d_obs=d_attn=d_e=64)

| Tensor | Shape | Role | Trained? |
|---|---|---|---|
| `observers` | `[8, 64, 5120]` | first-order observation: stance `s_i = x·O_i` | yes |
| `lora_A/B_{gate,up,down}` | 6 tensors, e.g. `A_gate [8,16,5120]` | expert deltas ΔM_i in branch form | yes |
| `W_q`, `W_k` | `[64,64]`, `[128,64]` | second-order attention over expert slots | **no** (fixed random features) |
| `struct_e` | `[8,64]` | frozen SVD-derived structural key material (§6) | no |
| `ema_win`, `rel_mem` | `[8]`, `[8,8]` | autopoietic state: cross-call win EMA, N×N relational memory | state, not weights |

Per layer: 11 284 992 params; ×16 layers = **180.6 M params, 688.8 MiB fp32**
(`adapters.pt`). The trunk's 27 B params are untouched.

### 2.2 The forward pass added at each of the 16 layers

1. **First-order observation** — `s = einsum(x, observers)` → stances `[B,T,8,64]`; `Ŝ` = L2-normalized.
2. **Second-order observation** — attention over the 8 expert slots: `Q=s·W_q`, `K=[s‖struct_e]·W_k`, `L0=QKᵀ/√64`; `scores = row-mean(L0)`. Experts observe each other's observations; there is **no router module and no aux loss**.
3. **Priors** — `logits = scores − κ_R·colmean(R̂) − α_e·ê − F_t` (popularity prior from unit-max-renormalized `rel_mem`, win-rate EMA prior, causal token fatigue `F_t` = decayed cumsum of this sequence's own wins, normalized `F/(1+mean F)`).
4. **Greedy stance-repulsion top-k=2** — two-pass (pass 1 seeds fatigue, pass 2 is final); each pick penalizes cosine-redundant stances (`penalty −= λ_r·cos(Ŝ,Ŝ_j)`); deterministic lowest-index tie-break.
5. **STE weights** — `w = votes_hard + (votes_soft − votes_soft.detach())`: hard routing forward, soft gradient backward, so all 8 observers get gradient even when losing.
6. **Expert deltas** — for each selected expert, the SwiGLU is *reconstructed* around the frozen trunk projections (`g' = silu(trunk.gate(x)+Δg_i x)`, `u' = trunk.up(x)+Δu_i x`, `y_i = trunk.down(silu(g')·u') + Δd_i(…)`), each delta gradient-checkpointed; `y = y_dense + Σ w_i·(y_i − y_dense_pinned)`.

### 2.3 Autopoietic state and the clock rule

`ema_win`/`rel_mem` update **only** in a training forward that is not an
activation-checkpoint recompute (`ferd_moe.autopoietic.in_recompute()` guard via
`context_fn`), so they age exactly once per micro-batch. Eval never mutates
them (`model.eval()` + `reset_autopoietic_state()` per pass) — this is what
makes the `full` config deterministic (verified: identical fp64 ΣNLL across
passes, `runs/eval/summary.json` determinism gate).

## 3. Differences vs. base Qwen3.8-27B, summarized

| Dimension | Base Qwen3.8-27B | ferd-moe upcycled (`full`) |
|---|---|---|
| MLP blocks | 64 dense SwiGLU | 48 dense + **16 router-free MoE** (top-2 of 8 LoRA experts over the same frozen MLP) |
| Routing | — | no router, no aux loss: greedy stance-repulsion + fatigue/EMA/relational priors |
| Trainable params | — | 180.6 M (0.67 % of 27 B); trunk 100 % frozen NF4 |
| Storage | bf16 54 GB / NF4 16.2 GB | NF4 16.2 GB trunk + 689 MiB fp32 adapters |
| FLOPs / token | dense MLP ×64 | dense MLP ×64 **+** 2 LoRA deltas ×16 layers — **strictly more compute, no sparsity saving** (trunk always runs; deltas are rank-16, cheap but not free) |
| Statefulness | stateless per forward | per-layer `ema_win`/`rel_mem` age across training forwards (never at eval) |
| Determinism | n/a | pinned: reset + fixed seed per eval pass, bitwise-equal ΣNLL |
| PPL (measured, seq 2048) | baseline 7.0435 / 11.6155 (wikitext2/c4) | **6.2194 / 11.5442** — full beats baseline by −0.82 / −0.07 |
| Routing health | n/a | H=0.92·log₂N, max win share 0.23, stance cosine ≤ gate (all gates pass) |

## 4. What is deliberately *not* different

- **Not a sparse MoE for inference speed.** The frozen trunk MLP runs for every
  token; experts are additive corrections. Throughput is base-or-worse; the
  benchmark (`scripts/benchmark_downstream.py`) measures exactly this.
- **No transformers fork** — drop-in installer, original module tree otherwise.
- Vision tower, MTP layer, and the 48 GDN layers are never touched.
- `dense` config ≡ base model bit-for-bit (the ablation that isolates the
  adapters' effect from the quantized trunk's).

## 5. Downstream benchmark (`scripts/benchmark_downstream.py`)

PPL is a proxy; the downstream suite measures what the trunk+adapters actually
do: GSM8K (100 test, greedy, exact final-number match), HumanEval (50, greedy
pass@1, sandboxed `exec`), needle-in-a-haystack + exact code copy at 2048 /
4096 / 8192 tokens (10 trials each, exact string match), and generation speed
(prefill/decode tok/s, peak VRAM) — `dense` vs `full` head-to-head, same loaded
model, one install, adapters loaded once. Results:
`runs/eval/downstream_benchmark.json`.
