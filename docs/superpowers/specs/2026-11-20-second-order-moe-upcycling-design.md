# Second-Order Observation MoE Upcycling for Qwen3.8-27B — Design

Date: 2026-11-20 · Status: APPROVED (v1; user elected v1 implementation this repo, 2026-11-20 — hierarchical group-leader/election/offload variants parked as possible v2)
Repo: ferd-llm · Target: single RTX 3090 (24 GB), 64 GB DDR5, Windows, Python 3.11

## 1. Intent and why

Convert the dense Qwen/Qwen3.8-27B into a **router-free Mixture-of-Experts** by
upcycling only the MLP sub-blocks of its 16 Full-Attention layers into
*SecondOrderUpcycledMoeBlocks*, motivated by Luhmann's systems theory: experts
are not dispatched by a learned router but **self-select** by observing each
other's observations (second-order observation). A token is processed by the
experts whose *stances* (modes of distinguishing) are mutually least redundant.
Success = measurable: WikiText-2 / C4 PPL does not regress meaningfully while
routing stays balanced with **zero auxiliary losses** and experts demonstrably
specialize without any router ever existing.

## 2. Ground truth from pre-flight (2026-11-20, `scripts/preflight_qwen38_3090.py`)

| Fact | Value |
|---|---|
| Architecture class | `Qwen3_5ForConditionalGeneration` (VLM wrapper; vision tower + 1 MTP layer present) |
| Checkpoint key prefix (text) | `model.language_model.layers.N.mlp.*` in the safetensors; the `AutoModelForCausalLM` loader applies a `language_model → model` prefix remap, so the **loaded** module path is `model.model.layers.N.mlp` (`Qwen3_5ForCausalLM`, text-only; vision/MTP keys ignored, never instantiated) |
| Layers | 64; `full_attention_interval=4`; full-attn indices exactly `[3,7,…,63]` (16), linear (GDN) 48 |
| Shapes | hidden 5120, intermediate 17408 → `gate_proj` `[17408, 5120]` bf16 |
| Streaming random access | 178 MB tensor via safetensors HTTP Range in 9.0 s (works) |
| CPU `torch.svd_lowrank(q=128)` | 0.45 s per `[17408,5120]` fp32 matrix; top-64 σ = 70.6 % of energy |
| Toolchain | torch 2.11.0+cu128, transformers 5.23.0 (native `qwen3_5`), peft 0.22.0, bitsandbytes 0.50.2 (NF4 CUDA OK), accelerate 1.16.0 |
| VRAM at rest | 22.7 GB free (desktop apps peaked at 23 GB earlier — training/eval needs a quiet session) |
| Disk | repo 55.6 GB (51.8 GiB), 66 GB free; full snapshot download in progress at design time |

## 3. Goals / non-goals / anti-goals

**Goals**
- G1 `SecondOrderUpcycledMoeBlock`: injectable `(num_experts, hidden_size, …)` so
  tiny synthetic CPU blocks exercise the identical production code path.
- G2 Drop-in installer `install_second_order_qwen(model, target_layers=…)`; no
  transformers fork; original `nn.Module` tree otherwise untouched.
- G3 Offline SVD-slice orthogonal LoRA init from unquantized weights (local copy;
  hub range-stream fallback) + N×N observation-matrix diagnostic.
- G4 QLoRA adaptation on the 3090 + WikiText-2/C4 PPL vs stock 4-bit baseline,
  with routing-diversity / entropy / relational-memory diagnostics.
- G5 Deterministic eval: explicit `reset_autopoietic_state()`; identical PPL twice.

**Non-goals**
- Vision tower and MTP layer (loaded frozen when present, never upcycled,
  excluded by loading text-only).
- MoE-ing the 48 Gated DeltaNet layers; inference-latency work; GGUF export;
  multi-GPU; generation/chat eval (PPL + routing diagnostics only).

**Anti-goals** (failure even if it "works")
- Any auxiliary load-balancing loss (the point of router-free).
- PPL regression > 0.5 nat vs baseline.
- Expert collapse (one expert > 50 % of wins) or all stances cosine > 0.7.
- A forked/vendored copy of transformers modeling code.

## 4. Approaches considered

- **A. LoRA-sibling experts over the shared frozen 4-bit MLP, additive residual**
  (chosen — the established core decision). The dense MLP stays as the trunk;
  each expert is a spectral-band LoRA delta on `gate/up/down`; output =
  `dense(x) + Σ_{i∈top-k} w_i·ΔM_i(x)`. Cheapest VRAM (~277 MB params at
  N=8, r=16), PPL floor protected by the intact trunk, SVD band init gives exact
  orthogonality for free, trivially dense-equivalent at Δ=0.
- **B. N full expert MLPs (classic sparse FFN).** True capacity growth but
  ~8×1.08 GB × 16 layers — an order of magnitude over VRAM. Discarded.
- **C. Learned router + aux load-balancing loss.** Classic upcycling; directly
  violates "router-free" and Luhmann's premise (no system may observe the
  observers from outside). Discarded.

Init source sub-decision: local snapshot once downloaded (fast, offline,
reproducible); `scripts/preflight_qwen38_3090.py` already proves the streaming
path as fallback.

## 5. Architecture — `SecondOrderUpcycledMoeBlock`

Replaces `model.language_model.layers[i].mlp` for the 16 full-attn layers.
Wraps (does not modify) the original dense MLP module `M`. All new state is
`float32` except LoRA A/B stored bf16.

```
x ──► M(x)  (frozen dense trunk, 4-bit)                    = y_dense
 │
 ├─► observers: s_i = x·O_i            O_i ∈ R^{d×d_obs}   (i = 0..N-1)
 │        S ∈ R^{B×T×N×d_obs}                    (first-order observation)
 │
 ├─► second-order observation (N×N attention over expert slots):
 │        Q = s·W_q  (d_obs→d_attn); K_j = [s_j ‖ e_j]·W_k  ((d_obs+d_e)→d_attn)
 │        e_j: frozen structural embedding (offline, §6); logits0 = QK^T/√d_attn
 │
 ├─► additive priors: logits = logits0 + κ_R·R̂ − α_f·F_t − α_e·ê
 │        R̂: renormalized relational memory (§5.4); F_t: causal fatigue (§5.3)
 │
 ├─► greedy stance-repulsion top-k (§5.2) → hard mask m_t ∈ {0,1}^N, k=2
 │        STE: votes = votes_hard + (votes_soft − votes_soft.detach())
 │        w_t = votes / votes.sum()      (gradients reach ALL N observers)
 │
 └─► y = y_dense + Σ_{i: m_i=1} w_i·ΔM_i(x)     (gradient-checkpointed per expert)
```

### 5.1 First-order observation (observer heads)
`O_i`: `Linear(hidden→d_obs=64, bias=False)`, init `N(0, 0.02/√d)`. No
normalization (kept minimal; ablation knob left to builder). Stances `S` are
L2-normalized copies `Ŝ` used for repulsion; raw `S` used as queries.

### 5.2 Greedy stance-repulsion selection + STE (no aux loss)
Vectorized greedy loop (k=2 for production, any k supported):

```
scores = votes_soft·N (per-token, per-expert logit)   # includes priors §5.3–5.4
sel ← ∅;  penalty ← 0
repeat k times:
    j ← argmax(scores + penalty)                # gather
    sel ∪= {j}; one-hot j
    penalty -= λ_r · cos_sim(Ŝ, Ŝ_j)[:, None, :] # redundancy vs already picked
λ_r = 1.0 by default
```
Ties broken deterministically by lowest index. `votes_hard` = renormalized
`softmax(logits+penalty) ⊙ mask`; STE combines hard/soft exactly as
`votes = votes_hard + (votes_soft − votes_soft.detach())` so every observer gets
gradient through `votes_soft` even when it loses selection.

### 5.3 Autopoietic state — homeostatic fatigue (dual-timescale)
- **Within-sequence (token-parallel)**: hard-win one-hot `W_t ∈ {0,1}^{B×T×N}`;
  `F_t = Σ_{s≤t} γ_tok^{t−s} · W_s`, γ_tok = 0.99. Computed as
  `cumsum` with per-chunk re-normalization (chunk 512) to stay numerically safe
  for long seqs; penalty `−α_f · F_t / (1 + F_t.mean(-1, keepdim=True))`,
  α_f = 0.05. (Normalized so fatigue cannot dominate logits as T grows.)
- **Cross-call (persistent)**: EMA win-rate per expert `ê ∈ R^N`, β = 0.999,
  updated under `torch.no_grad()` on every **training forward that is not a
  checkpoint recompute** (see clock rule below); penalty `−α_e · ê`, α_e = 0.05.
  Buffer lives in the block, shared across batches,
  `register_buffer(persistent=True)` → saved in checkpoints.
- **Update clock rule (hard requirement).** Decoder layers are
  `GradientCheckpointingLayer`s: with `use_reentrant=False` the layer forward is
  re-executed verbatim during backward, so any buffer write in `forward` would
  fire twice per micro-batch (× grad-accum per optimizer step). The block must
  skip all autopoietic/diagnostic-state writes while inside a recompute, using
  a module-level flag set by the `context_fn` pair passed via
  `model.activation_checkpointing_enable(activation_checkpointing_kwargs=
  {"use_reentrant": False, "context_fn": ferd_moe.autopoietic.ckpt_context})`.
  β=0.999 is defined **per training forward (micro-batch clock)**;
  grad-accum scales the effective time constant — scripts log the effective β.
  T1 asserts: with real `torch.utils.checkpoint` wrapping, one update per
  forward+backward, not two.

### 5.4 Relational memory (N×N)
Per-layer buffer `R ∈ R^{N×N}`, λ_R = 0.99:
`R ← λ_R·R + (1−λ_R)·mean_tokens(A_detached)` where A is the row-normalized
second-order attention matrix (`A[t,i,j]` = how much expert i's observation
attended to expert j at token t). As a prior it scalarizes to a **negative
popularity prior** on selection logits — the only per-expert scalar derivable
from R without a direction choice is inbound attention mass (column means):
`prior_i = −κ_R · colmean(R̂)_i`, `R̂ = R / max(R.max(), ε)` (unit-max),
κ_R = 0.25. Rationale: the memory of realized observation patterns makes
over-watched experts less attractive — a router-free homeostatic balancing
term paired with fatigue (a positive prior would amplify winner-take-all and
break the entropy gate). Row means ("who i watches") are not per-expert
scalars; diagonal-only was rejected (discards structure the block just learned).

### 5.5 State reset & determinism
`reset_autopoietic_state()` zeroes `ê`, `R` (all layers), and any fatigue
buffers. `Block.forward` must not mutate autopoietic state when
`self.training is False`. PPL/eval scripts call reset before every pass.

### 5.6 Expert deltas ΔM_i
LoRA **parallel branches** — NF4 storage has no materializable `W`, so
`(W_g+Δg_i)x` is written symbolically; implementation is branch-form and the
SwiGLU/down reconstruction is re-done in the block:
```
g'  = silu(M.gate(x)  + B_g,i·A_g,i·x)
u'  = M.up(x)         + B_u,i·A_u,i·x
y_i = M.down(silu(g')·u') + B_d,i·A_d,i·(silu(g')·u')     # qwen3_5 has no bias
ΔM_i(x) = y_i − M(x)
y = M(x) + Σ_{i selected} w_i · s_init · ΔM_i(x)
```
`MatMul4Bit.backward` dequantizes on the fly, so gradients from block t's LoRAs
flow through all frozen lower trunk layers (verified in bnb 0.50.2 source).
`init_scale` s_init = 0.1 default (see §6 band-doubling note); B carries the
scale in the artifact so selection weights stay interpretable.
Each expert delta computed under `torch.utils.checkpoint`; selected experts are
looped in a Python loop over at most k experts (no materialized N×T×I).
**Dtype protocol (pinned, tested):** trunk runs in model dtype (bf16); the
block upcasts the small tensors it owns (`x`→fp32 for observers/selection,
downcast per-expert deltas to model dtype before the trunk residual add).

## 6. Offline SVD initialization (`svd_init.py`)

Per target layer L: bf16 `W_g, W_u, W_d` (local file, or hub Range-stream).
`torch.svd_lowrank(W, q=N·r)`; **bands**: expert i owns contiguous ranks
`[i·r, (i+1)·r)` of the descending spectrum (pre-flight: q=128 covers ~100 % of
captured energy, top-64 = 70.6 %).
```
A_g,i = (S_band^{1/2} ⊙ U_band^T)   # r×5120,  B_g,i = U_band · S_band^{1/2}   # 17408×r
```
same construction for `W_u`, `W_d` (each projection SVD'd independently — my
call: orthogonality is per-expert-per-projection). Rows of each `A` are
orthonormal after scaling — verified numerically in tests. `B` is written as
`s_init · B` (s_init default **0.1**): the raw band delta re-adds up to ~30 %
of the projection's spectral energy *on top of* the trunk (§5.6 is additive,
not replacement), which at init with near-uniform selection would wreck PPL;
s_init attenuates the doubling while keeping the band **directions** and the
row-orthogonality of `A` exact. `--init-scale` exposed on the init CLI.
**Structural embedding** (frozen key material): per projection, the
17408-aligned singular vectors (`U` for gate/up; `V` for `W_d ∈ R^{5120×17408}`);
fixed Gaussian `G ∈ R^{17408×64}` seeded `1_000_003 + L` (per projection:
`+0/+1/+2`); `e_i = normalize( Σ_p Gᵀ Σ_{k∈band_i(p)} √σ_k · u_k^{(p)} )`
(sum over the three projections — my call). Attention widths: `d_attn = d_obs =
64`; `W_q (64→64)`, `W_k (128→64)` init `N(0, 0.02/√d_in)`.
Output artifact: `init_N{N}_r{r}.safetensors` (+ JSON manifest: q, bands, seeds,
`init_scale`, per-layer σ-spectrum, orthogonality report) and the N×N
observation matrix from `e` (cosine of structural embeddings) as a diagnostic.

## 7. Installer (`install.py`)

`install_second_order_qwen(model, *, target_layers=None, init_state=None, **block_kwargs)`:
- `target_layers=None` → auto-detect from `config.layer_types` (present on
  `Qwen3_5TextConfig`; always materialized from `full_attention_interval` even
  when absent from config.json — verified in transformers 5.23 source), indices
  where `layer_type == "full_attention"`; explicit list overrides.
- Decoder `nn.ModuleList` resolution: primary path by loaded class —
  `Qwen3_5ForCausalLM` → `model.model.layers` (the `AutoModelForCausalLM` load
  remaps checkpoint prefix `language_model` → `model`; see §2); fallback:
  generic discovery (largest ModuleList ≥32 whose entries have `.mlp`) covers
  `ForConditionalGeneration` (`model.language_model.layers`) and synthetic
  test models. Verified live by pre-flight §4 runtime discovery.
- Wrap each `.mlp` in-place → `SecondOrderUpcycledMoeBlock`; never double-wrap
  (idempotent, asserts). Apply `init_state` slices if given.
- Freeze all params except observers + LoRA A/B; return manifest
  `{target_layers, trainable_params, trainable_MB, block_kwargs}`.
- `model.set_autopoietic_reset()` convenience injected on the root model.
- Diagnostic mode: `set_dense_only(True)` on all blocks → bit-identical residuals
  to stock model (test G2 guarantee).

## 8. Memory budget on the 3090 (defaults N=8, r=16, top-k=2)

| Item | Value |
|---|---|
| 4-bit NF4 text-only weights (27B−vision−MTP) | **16.2 GB measured** (preflight §4: `weights_vram_MiB 16535`, `load_s` from local nvme ≈ 6 min) |
| Eval forward, seq 1024 no_grad, sdpa | +1.4 GB (torch peak alloc 17 588 MiB incl. weights; logits [1,1024,248320] bf16 = 0.49 GB) |
| LoRA params (N·16 layers·3 proj·2 mat·r·(d+I)) | ~277 MB bf16 |
| grads + 8-bit Adam states | ~0.9 GB |
| Activations, grad-checkpointed, seq 1024, bs 1, sdpa | ~2–3 GB |
| Observers + buffers + diagnostics | < 0.15 GB |
| Desktop/system baseline | ~2–5 GB (non-deterministic — see below) |
| **Peak target** | **≈ 19–22 GB torch-reserved** — fits only with a quiet desktop |

Measured run left **0 MiB OS-free** after the eval forward (torch reserved
≈ 18 GB + desktop). Consequences: (1) training scripts must
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and call
`torch.cuda.empty_cache()` between phases; (2) T3 starts at **seq 1024**,
seq 2048 eval only after a measured headroom check at that moment;
(3) the user must close VRAM-hungry apps for training/eval (documented).
Fallback ladder when tight: seq 1024 → r 16 (from 32) → N 8 (from 16);
last resort `activation_checkpointing_enable(..., offload=True)` (built into
transformers 5.23, CPU activation offload).
r=32 doubles LoRA to ~554 MB params / ~2.2 GB with optimizer — still fits;
default is **r=16**, `--r 32` available. N=16 is likewise supported, default **8**.

## 9. Training & evaluation scripts

- `scripts/svd_init_qwen38.py` — §6 over all 16 layers (local or `--stream`);
  writes init artifact + orthogonality report + structural cosine heatmap PNG.
- `scripts/train_qwen38_3090.py` — text-only 4-bit load:
  `AutoModelForCausalLM.from_pretrained(ckpt, quantization_config=BitsAndBytesConfig(nf4, …), device_map={"":0}, dtype=torch.bfloat16, attn_implementation="sdpa")`
  — maps to `Qwen3_5ForCausalLM`, drops vision/MTP structurally (no
  `language_model_only` kwarg exists in transformers 5.23). FA2 is not
  installable on Windows; sdpa is the path everywhere. installer, init
  artifact, `bitsandbytes.optim.AdamW8bit`
  (adapters 1e-4, observers 5e-4, warmup 3 %, cosine), wikitext-2-train packed
  seq 1024 (seq 2048 only with confirmed headroom — vocab 248 k logits dominate
  the activation line), grad-accum 16, default `--steps 500`, grad-ckpt via
  `activation_checkpointing_enable({"use_reentrant": False, "context_fn": …})` (§5.3),
  per-step logs: win histogram, selection entropy H (norm. by log₂N), mean
  pairwise stance cosine of selected experts, fatigue/EMA trace, R spectral norm.
  Saves `adapters.pt` (LoRA+observers+state buffers only, ~300 MB).
- `scripts/eval_ppl_qwen38.py` — same load; three configs: stock-4bit baseline
  (no install), upcycled-dense-only (ablation), upcycled-full; WikiText-2-test +
  C4-val first 64 k tokens, seq 2048, reset autopoietic state per pass;
  emits table + per-layer expert-utilization and R heatmaps.
- **Success gate**: upcycled ≤ baseline + 0.15 PPL; H ≥ 0.85·log₂N (H normalized
  by log₂N, i.e. ≥ 0.85); mean stance
  cosine ≤ 0.3; no expert > 50 % of wins (train log, not enforced by loss).

## 10. Verification suite

**T1 fast pytest (CPU, synthetic `d=128,N=4,k=2,d_obs=16`, target < 10 s):**
shape invariance (with/without positional padding); STE → nonzero grad on all
observers including never-selected ones; greedy repulsion picks a
cosine-disjoint second expert on crafted twin-stance inputs (and vanilla top-k
would not); fatigue causality (perturb t′>t leaves F_t) + decay matches loop
reference; `reset_autopoietic_state()` → bitwise-equal logits on repeated eval
passes; `dense_only` bit-identical to wrapped trunk; installer idempotence +
trainable/freezing manifest on a synthetic qwen-named mini model; init loader
orthogonality (A·Aᵀ rows orthonormal within tol); **real
`torch.utils.checkpoint` wrap → exactly one autopoietic buffer update per
forward+backward** (§5.3 clock rule); **dtype protocol: bf16 in / bf16 out,
fp32 only in block-owned computation**.

**T2 offline real-weights diagnostic (CPU, streamed):** SVD init of all 16
layers + structural embedding N×N cosine matrix report (runs pre-training).

**T3 3090 end-to-end:** pre-flight §4 with `--checkpoint` (real 4-bit load VRAM);
short training run (50 steps) + eval matrix of §9 on real model; artifacts under
`runs/` (git-ignored).

## 11. Repository layout

```
src/ferd_moe/{__init__,block,autopoietic,install,svd_init,diagnostics}.py
scripts/{preflight_qwen38_3090,svd_init_qwen38,train_qwen38_3090,eval_ppl_qwen38}.py
tests/test_{block_ste,fatigue,greedy,installer,init_orthogonal,dense_equivalence}.py
docs/superpowers/specs/2026-11-20-second-order-moe-upcycling-design.md
```
`pyproject.toml` minimal (no deps pinned beyond present versions; `src` layout,
`pip install -e .`), `runs/` gitignored.

## 12. Decisions log

**User-settled (from prior sessions):** hard top-k + STE; stance ⊕ frozen SVD
keys; greedy stance-repulsion; dual-timescale EMA fatigue + relational memory;
drop-in sibling installer; 4-bit frozen base; 16 full-attn targets; d_obs=64;
no aux losses.

**My calls (correctable):** N=8 default (16 flag); r=16 default (32 flag); q=N·r
spectrum-band expert slicing (8×16=128 ranks); SVD each projection separately;
`init_scale`=0.1 baked into B — raw band delta re-added on top of the trunk
would wreck PPL at init, scaling preserves directions + A-orthogonality;
structural embedding from 17408-aligned singular vectors (U for gate/up, V for
down), fixed Gaussian `G` seeded `1_000_003+L` per projection, summed across
projections; `d_attn = d_obs = 64`, W_q/W_k init `N(0, 0.02/√d_in)`;
R-prior = **negative popularity prior** `−κ_R·colmean(R̂)` (positive prior
rejected: amplifies collapse); autopoietic updates fire per training forward,
**never inside checkpoint recompute** (`context_fn` guard), β on micro-batch
clock; fatigue normalization `F/(1+mean F)`; eval never mutates autopoietic
state; text-only load = `AutoModelForCausalLM` → `Qwen3_5ForCausalLM`
(`language_model_only` does not exist in 5.23; builder check verified the
`language_model → model` prefix remap and that vision/MTP are never
instantiated); MTP + vision out of scope; module path `model.model.layers` for
`ForCausalLM`, generic discovery fallback; manual in-block parallel-branch LoRA
(NF4 has no materializable W; not peft's `LoraModel`), `AdamW8bit` from
`bitsandbytes.optim` (not peft — builder-check correction); sdpa everywhere
(no FA2 on Windows); chunk-safe decayed cumsum; artifact format safetensors +
JSON manifest.

## 13. Left to the builder

Exact hyperparameter sweep when defaults regress (α_f/α_e/κ_R/λ_r); whether
observers want LayerNorm; checkpoint resume format details; C4 slice download
mechanism (datasets vs local jsonl); CUDA graph / torch.compile experiments are
out. All must preserve the test-visible contracts in §5, §7, §10.
