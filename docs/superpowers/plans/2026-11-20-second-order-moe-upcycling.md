# Second-Order Observation MoE (v1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upcycle the 16 full-attention MLP layers of Qwen3.8-27B into a router-free Second-Order Observation MoE (N=8 LoRA experts, greedy stance-repulsion top-2 with STE, token fatigue + EMA win-rate + relational-memory priors), and train/evaluate it on one RTX 3090.

**Architecture:** The frozen Qwen MLP trunk stays the dense main path; a thin per-expert LoRA delta branch is selected by an autopoietic observer network (observers → second-order expert×expert attention → additive priors → greedy top-k). All selection state (fatigue, win-rate EMA, relational memory) is non-learned, gradient-free buffer state that never enters checkpoints. Everything is a monkey-patch over HuggingFace `transformers`; trunk weights untouched, quantization preserved.

**Tech stack:** Python 3.11, torch 2.11.0+cu128, transformers 5.23.0, bitsandbytes 0.50.2 (NF4 4-bit), accelerate 1.16.0, safetensors 0.8.0, numpy 2.4.6, datasets 5.2.0, pytest 9.2.0, matplotlib (added in Task 6).

Spec: `docs/superpowers/specs/2026-11-20-second-order-moe-upcycling-design.md` (approved). Checkpoint ground truth: `Qwen/Qwen3.8-27B`, text config `Qwen3_5TextConfig` — 64 layers, `full_attention_interval=4`, `layer_types` present, `hidden_size=5120`, `intermediate_size=17408`; full-attention layers `[3,7,…,63]`; text module path `model.model.layers.<L>.mlp`; loaded via `AutoModelForCausalLM` (prefix remap drops vision tower; verified in `scripts/preflight_qwen38_3090.py` / `preflight_out.json`).

## Global Constraints

- Hardware: single RTX 3090 (24 GB), 64 GB RAM, Windows, Python 3.11. Every GPU script sets `os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")` **before importing torch** and calls `torch.cuda.empty_cache()` between load/train/eval phases.
- Quantization: bitsandbytes NF4 only (`load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True`). **Never** torchao/fp8/Unsloth. Never mutate trunk weight dtype — upcasting an NF4 module's weight raises.
- Model loading: `AutoModelForCausalLM.from_pretrained(ckpt, quantization_config=…, dtype=torch.bfloat16, device_map={"":0}, attn_implementation="sdpa")` (verified names: transformers 5.23 uses `dtype=`, `activation_checkpointing_enable(activation_checkpointing_kwargs=…)` — not `gradient_checkpointing_enable`; verified `context_fn` protocol below).
- Only the `mlp` module of target layers is replaced. No router module, no auxiliary losses, no capacity factor, no transformers fork, no custom CUDA.
- Hyperparameters (spec §11): default N=8, r=16, top_k=2, d_obs=d_attn=d_e=64, **λ_r=1.0, α_f=0.05, α_e=0.05, κ_R=0.25, γ_tok=0.99, β=0.999, λ_R=0.99, s_init=0.1**; train lr adapters 1e-4 / observers 5e-4, AdamW8bit, warmup 3% cosine, seq 1024 (fallback 512), grad-accum 16, steps 500; eval seq 2048 (fallback 1024).
- Block forward runs its math in **fp32 internally**, output cast back to the input dtype; all block state (`observers`, `ema_win`, `rel_mem`, `last_mask`, `struct_e`) stored fp32; LoRA `A/B` also fp32 (deviation from spec's bf16 storage note: only ~1.7 M params/layer, fp32 is free and gives AdamW8bit a cleaner operating range).
- Test budget: Task 1–5, 7 tests run on **CPU** with `d=128, N=4, k=2, d_obs=d_attn=d_e=16, rank=8`, each file < 10 s.
- Outputs/artifacts go under `runs/` (gitignored): `runs/init/`, `runs/train/`, `runs/eval/`, `runs/data/`.
- Commit after every task; test file always committed before/with its implementation (TDD).

## Deviations from spec (explicit, decided here)

1. **`context_fn` protocol (torch 2.11.0+cu128, verified experimentally this session):** `context_fn` is a **callable returning a 2-tuple `(forward_cm, recompute_cm)` of context-manager instances** (a plain list raises `TypeError`, factories raise `… does not support the context manager protocol`). The recompute CM is entered only around backward-recompute. `ferd_moe.autopoietic.ckpt_context` implements exactly this.
2. **Selection score collapse N×N→N (spec silent):** per-expert selection score = **row-mean of the second-order attention logits**, `scores[b,t,i] = mean_j q_i·k_j/√d_attn` ("how broadly does this expert's stance resonate with the observed group"). The full N×N attention `A` still feeds relational memory.
3. **SVD split (reconciles spec §6 formula with §10 test "rows of each A orthonormal"):** `A_i = V_bandᵀ` (rows exactly orthonormal), `B_i = U_band·diag(S_band)·init_scale`. Product still equals the exact band projection `U_band diag(S_band) V_bandᵀ`; `s_init` is baked into **B only**, so there is no double-scaling contradiction between §5.6 and §6 (forward never multiplies by `s_init`).
4. **Expert dispatch loop (interpreting §5.6 "python loop over ≤k experts… no N×T×I"):** selection is per-token, so the loop is over the N experts with a **per-token masked gather** (`x[mask[..., i]]`); at most `k` experts contribute to any token and only ≤ `k·T/B` token-rows ever enter memory. Materializing N×T×I is still impossible, as specced.
5. **Re-install = error:** `install_second_order_qwen` raises `RuntimeError` on an already-wrapped layer (spec §7 "idempotent, asserts" read as hard guard — silent skip would hide config drift).
6. **`W_q`/`W_k` are fixed random features** (trained=False), per §7's freeze list naming only observers + LoRA. Ablation `--train-attn` is a builder-level experiment, not v1.
7. **`last_mask`**: block keeps a **non-persistent** buffer `last_mask` (last forward's hard mask) written every forward including eval. It is not autopoietic state — the no-mutation-in-eval and recompute rules apply to `ema_win`/`rel_mem`/`diag_win_counts` only. It gives the eval script a zero-risk way to build utilization heatmaps.
8. `datasets` C4 id for §13: `load_dataset("allenai/c4", "en", split="validation", streaming=True)` (the "allenai/c4 113.4 GB" scare in §13 refers to all configs; `en` streaming fetches only consumed shards).

## File Structure

```
pyproject.toml                      # package ferd_moe (src layout), pytest config
.gitignore                          # runs/, __pycache__/, *.egg-info/, .pytest_cache/
src/ferd_moe/__init__.py            # public API re-exports (grown task by task)
src/ferd_moe/block.py               # SecondOrderUpcycledMoeBlock + greedy_stance_repulsion
src/ferd_moe/autopoietic.py         # decayed_cumsum, recompute guard, ckpt_context
src/ferd_moe/install.py             # installer, layer discovery, dense-only, reset injection
src/ferd_moe/svd_init.py            # SVD band init, struct embeddings, artifact save/load, weight fetch
src/ferd_moe/diagnostics.py         # H, max share, mean stance cos, spectral norm, per-layer metrics
scripts/svd_init_qwen38.py          # CLI: one-time init artifact over 16 real layers
scripts/train_qwen38_3090.py        # CLI: QLoRA+STE training (3090, 4-bit)
scripts/eval_ppl_qwen38.py          # CLI: PPL matrix baseline/dense/full + heatmaps + gates
tests/conftest.py                   # SynthMLP / SynthQwen fixtures
tests/test_greedy.py
tests/test_fatigue.py
tests/test_block_ste.py
tests/test_installer.py
tests/test_dense_equivalence.py
tests/test_init_orthogonal.py
tests/test_diagnostics.py
```

Run tests from repo root: `python -m pytest tests/<file> -q`.

---

### Task 1: Scaffolding + `greedy_stance_repulsion`

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/ferd_moe/__init__.py`, `src/ferd_moe/block.py`
- Test: `tests/test_greedy.py`

**Interfaces:**
- Produces: `ferd_moe.block.greedy_stance_repulsion(scores: Tensor, stances_l2: Tensor, k: int, lam_r: float = 1.0) -> tuple[Tensor, Tensor]` — `scores [B,T,N]` fp32; `stances_l2 [B,T,N,d]` L2-row-normalized; returns `(mask [B,T,N] float 0/1, votes_hard [B,T,N] softmax-renormalized over selected)`. Consumed by Task 3 block.
- `ferd_moe/__init__.py` initially exports only `greedy_stance_repulsion`.

**Steps:**

- [ ] Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "ferd-moe"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "torch>=2.11", "transformers>=5.23", "bitsandbytes>=0.50.2",
  "accelerate>=1.16", "safetensors>=0.8", "numpy>=2.4", "huggingface_hub",
]

[project.optional-dependencies]
dev = ["pytest>=9.2", "datasets>=5.2", "matplotlib"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

Create `.gitignore`: `runs/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `*.err`, `*.log`. Install editable: `python -m pip install -e .` then `python -c "import ferd_moe"` → exit 0.

- [ ] Write failing `tests/test_greedy.py`:

```python
import pytest, torch
from ferd_moe.block import greedy_stance_repulsion

def _toy(B=2, T=5, N=4, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    scores = torch.randn(B, T, N, generator=g)
    st = torch.randn(B, T, N, d, generator=g)
    return scores, st / st.norm(dim=-1, keepdim=True)

def test_mask_shapes_and_votes_renormalized():
    s, st = _toy()
    mask, votes = greedy_stance_repulsion(s, st, k=2, lam_r=1.0)
    assert mask.shape == s.shape and votes.shape == s.shape
    assert torch.equal(mask.sum(-1), torch.full(s.shape[:2], 2.0))
    assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}
    assert torch.allclose(votes.sum(-1), torch.ones(s.shape[:2]), atol=1e-6)
    assert (votes[mask == 0] == 0).all()

def test_second_pick_avoids_redundant():
    # vanilla top-2 would be experts 0,1 (identical stance); repulsion picks 0,2
    s = torch.tensor([[[1.0, 0.9, 0.0, -1.0]]])
    e = torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]], [[0.7, 0.7]]])
    st = e.unsqueeze(0) / e.norm(dim=-1, keepdim=True).unsqueeze(0)
    mask, _ = greedy_stance_repulsion(s, st, k=2, lam_r=1.0)
    assert mask[0, 0].tolist() == [1.0, 0.0, 1.0, 0.0]

def test_deterministic_lowest_index_on_ties():
    s = torch.zeros(1, 3, 4); st = torch.zeros(1, 3, 4, 6); st[..., 0] = 1.0
    mask, _ = greedy_stance_repulsion(s, st, k=2, lam_r=1.0)
    for t in range(3):
        assert mask[0, t].tolist() == [1.0, 1.0, 0.0, 0.0]

def test_k_out_of_range_raises():
    s, st = _toy()
    with pytest.raises(ValueError):
        greedy_stance_repulsion(s, st, k=0)
    with pytest.raises(ValueError):
        greedy_stance_repulsion(s, st, k=5)
```

- [ ] Run `python -m pytest tests/test_greedy.py -q` → FAIL (`ModuleNotFoundError: ferd_moe.block` / import error).
- [ ] Implement in `src/ferd_moe/block.py` (spec §5.2; vectorized greedy loop — no Python loop over tokens):

```python
def greedy_stance_repulsion(scores, stances_l2, k, lam_r=1.0):
    B, T, N = scores.shape
    if not 1 <= k <= N:
        raise ValueError(f"k must be in [1, N={N}], got {k}")
    idx = torch.arange(N, device=scores.device, dtype=scores.dtype)
    penalty = torch.zeros_like(scores)
    mask = torch.zeros_like(scores)
    for _ in range(k):
        pick = (scores + penalty - 1e-9 * idx).argmax(dim=-1)   # tie -> lowest index
        oh = torch.nn.functional.one_hot(pick, N).to(scores.dtype)
        mask += oh
        cos = (stances_l2 * oh.unsqueeze(-1)).sum(-2)            # stance of the picked expert
        penalty = penalty - lam_r * cos.unsqueeze(-1)
    votes = torch.softmax(scores + penalty, dim=-1) * mask
    return mask, votes / votes.sum(-1, keepdim=True).clamp_min(1e-12)
```

`__init__.py`: `from .block import greedy_stance_repulsion` + `__all__`.
- [ ] Run tests → 4 PASS.
- [ ] Commit: `git add -A && git commit -m "feat: project scaffold + greedy stance-repulsion top-k"`

---

### Task 2: `autopoietic` — chunked token fatigue + recompute guard

**Files:**
- Create: `src/ferd_moe/autopoietic.py`
- Test: `tests/test_fatigue.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `decayed_cumsum(mask01: Tensor, gamma: float, chunk: int = 512) -> Tensor` — `mask01 [B,T,N]` 0/1 → `F [B,T,N]`, `F[t] = Σ_{s≤t} γ^(t-s)·mask[s]`, chunk-stable (T not a multiple of `chunk` OK).
  - `in_recompute() -> bool`, `ckpt_context()` — per Global Constraint deviation 1: returns `(fwd_cm, recompute_cm)`; entering `recompute_cm` increments a module-level depth counter consumed by `in_recompute()`.
  - Consumed by Task 3 block (fatigue + state-write guard) and Task 8 train script (`context_fn`).

**Steps:**

- [ ] Write failing `tests/test_fatigue.py`:

```python
import contextlib, torch, torch.nn as nn
from torch.utils import checkpoint
from ferd_moe.autopoietic import decayed_cumsum, in_recompute, ckpt_context

def test_matches_loop_reference_across_chunk_boundaries():
    g = torch.Generator().manual_seed(1)
    m = (torch.rand(2, 1300, 3, generator=g) < 0.3).float()
    out = decayed_cumsum(m, gamma=0.99, chunk=512)
    ref = torch.zeros_like(m)
    for t in range(m.shape[1]):
        prev = ref[:, t - 1] if t else 0.0
        ref[:, t] = 0.99 * prev + m[:, t]
    assert torch.allclose(out, ref, atol=1e-4)

def test_is_causal_future_does_not_leak_back():
    g = torch.Generator().manual_seed(2)
    m1 = (torch.rand(1, 700, 4, generator=g) < 0.3).float()
    m2 = m1.clone(); m2[:, 500:] = 1.0
    assert torch.allclose(decayed_cumsum(m1, 0.99)[:, :499],
                          decayed_cumsum(m2, 0.99)[:, :499], atol=1e-6)

def test_single_autopoietic_update_per_checkpointed_step():
    calls = {"n": 0}
    class M(nn.Module):
        def forward(self, x):
            if not in_recompute():
                calls["n"] += 1
            return x * 2.0
    x = torch.randn(4, 4, requires_grad=True)
    y = checkpoint.checkpoint(M(), x, use_reentrant=False, context_fn=ckpt_context)
    y.sum().backward()
    assert calls["n"] == 1          # would be 2 without the guard
```

- [ ] Run → FAIL.
- [ ] Implement `autopoietic.py`. Fatigue algorithm (within-chunk scaled cumsum; carry between chunks):

```python
import contextlib

_RECOMPUTE_DEPTH = 0

def in_recompute() -> bool:
    return _RECOMPUTE_DEPTH > 0

def ckpt_context():
    """torch 2.11 context_fn protocol: callable -> (forward_cm, recompute_cm)."""
    @contextlib.contextmanager
    def _fwd():
        yield
    @contextlib.contextmanager
    def _rec():
        global _RECOMPUTE_DEPTH
        _RECOMPUTE_DEPTH += 1
        try:
            yield
        finally:
            _RECOMPUTE_DEPTH -= 1
    return _fwd(), _rec()

def decayed_cumsum(mask01, gamma, chunk=512):
    B, T, N = mask01.shape
    out = torch.empty_like(mask01)
    carry = torch.zeros(B, N, device=mask01.device, dtype=mask01.dtype)
    for t0 in range(0, T, chunk):
        seg = mask01[:, t0:t0 + chunk]                       # b, L, n
        L = seg.shape[1]
        pw = gamma ** -torch.arange(L, device=seg.device, dtype=seg.dtype)
        acc = torch.cumsum(seg * pw[:, None], dim=1) * (gamma ** torch.arange(L, device=seg.device, dtype=seg.dtype))[:, None]
        decayed = carry.unsqueeze(1) * (gamma ** (torch.arange(L, device=seg.device, dtype=seg.dtype) + 1))[:, None]
        out[:, t0:t0 + chunk] = acc + decayed
        carry = out[:, t0 + L - 1]
    return out
```

Numerical note: with `chunk=512, γ=0.99` the worst factor is `γ⁻⁵¹¹ ≈ 165` — safe in fp32; do **not** raise chunk above 1024.
- [ ] Run tests → 3 PASS.
- [ ] Commit: `"feat: chunked token fatigue + activation-checkpoint recompute guard"`

---

### Task 3: `SecondOrderUpcycledMoeBlock` (STE, priors, state, dtypes)

**Files:**
- Modify: `src/ferd_moe/block.py`, `src/ferd_moe/__init__.py`
- Create: `tests/conftest.py`
- Test: `tests/test_block_ste.py`

**Interfaces:**
- Consumes: `greedy_stance_repulsion(scores, stances_l2, k, lam_r)` (Task 1), `in_recompute()`, `decayed_cumsum(mask01, gamma, chunk)` (Task 2).
- Produces (exact names Task 4+8/9 use):
  - `class SecondOrderUpcycledMoeBlock(trunk, *, num_experts: int, rank: int, hidden_size: int, intermediate_size: int, d_obs=64, d_attn=64, d_e=64, top_k=2, lam_r=1.0, alpha_f=0.05, alpha_e=0.05, kappa_R=0.25, gamma_tok=0.99, beta=0.999, lambda_R=0.99)`. `trunk` must expose children `gate_proj (d→i), up_proj (d→i), down_proj (i→d), act_fn`; the block stores it as `self.trunk`.
  - Params (fp32, `requires_grad=True`): `observers [N, d_obs, hidden]` init `randn·0.02/√hidden`; `W_q [d_obs, d_attn]` init `randn·0.02/√d_obs`; `W_k [d_obs+d_e, d_attn]` init `randn·0.02/√(d_obs+d_e)`, both `requires_grad=False` (fixed random features, deviation 6); `lora_A_gate/lora_A_up [N, r, hidden]`, `lora_B_gate/lora_B_up [N, inter, r]`, `lora_A_down [N, r, inter]`, `lora_B_down [N, hidden, r]` — **all zeros** at construction.
  - Buffers (persistent): `struct_e [N, d_e]` zeros, `ema_win [N]` zeros, `rel_mem [N, N]` zeros, `diag_win_counts [N]` zeros; non-persistent: `last_mask [N]` zeros.
  - `forward(x [B,T,hidden]) -> [B,T,hidden]` (cast back to `x.dtype`); `set_dense_only(flag: bool)`; property `dense_only: bool`; `reset_autopoietic_state() -> None`; `apply_init(state: Mapping[str, Tensor]) -> None` reading keys `experts.{i}.{gate_proj|up_proj|down_proj}.{A|B}` + `struct_e` (shape-checked, exact-key, loaded by Task 5 artifact loader).

**Steps:**

- [ ] Write `tests/conftest.py`:

```python
import torch, torch.nn as nn

class SynthMLP(nn.Module):
    """Children named exactly like Qwen3 MLP: gate_proj, up_proj, down_proj, act_fn."""
    def __init__(self, d=128, i=256):
        super().__init__()
        self.gate_proj = nn.Linear(d, i, bias=False)
        self.up_proj = nn.Linear(d, i, bias=False)
        self.down_proj = nn.Linear(i, d, bias=False)
        self.act_fn = nn.SiLU()
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

- [ ] Write failing `tests/test_block_ste.py` (tiny dims `d=128, i=256, N=4, r=8, d_obs=d_attn=d_e=16`). Tests (each one `block = SecondOrderUpcycledMoeBlock(SynthMLP(d=128,i=256), num_experts=4, rank=8, hidden_size=128, intermediate_size=256, top_k=2, d_obs=16, d_attn=16, d_e=16)`; `x = randn(1, 48, 128) * 0.1`):
  - `test_dense_only_bitwise`: `set_dense_only(True)` → `torch.equal(out, trunk(x))` (float32).
  - `test_shape_and_batch_composition_invariance`: rows of `x` run alone give same outputs as inside a padded batch (`x_pad[1] = 0`; per-token MLP ⇒ compare block(x) vs block(x_pad)[0] allclose 1e-6).
  - `test_ste_grads_reach_every_observer`: `out.sum().backward()` → `block.observers.grad` has all N rows nonzero (STE path through `votes_soft` reaches never-picked experts; mask path reaches picked ones).
  - `test_eval_is_bitwise_deterministic_and_state_free`: eval mode: two forwards `torch.equal`; `ema_win/rel_mem/diag_win_counts` bitwise unchanged after forwards.
  - `test_reset_restores_bitwise_determinism`: eval→run1 (store); train mode→3 forwards (state now nonzero); `reset_autopoietic_state()`; eval→run2 `torch.equal(run1, run2)` and buffers all zero.
  - `test_bf16_in_bf16_out`: trunk+block cast `.to(torch.bfloat16)`, x bf16 → `out.dtype == torch.bfloat16` and all params still fp32 (`block.observers.dtype == torch.float32`).
  - `test_recompute_writes_state_once`: training mode, wrap block in `checkpoint.checkpoint(block, x, use_reentrant=False, context_fn=autopoietic.ckpt_context)`, `out.sum().backward()` → `diag_win_counts` equals counts from a no-checkpoint training forward (not doubled).
  - `test_zero_lora_delta_equals_dense`: freshly constructed (B=0) training-mode forward → `torch.allclose(out, trunk(x), atol=1e-4)` (delta = w·(y_i − dense) = 0; tolerance for the fp32/extra-arith path).
- [ ] Run → FAIL.
- [ ] Implement `SecondOrderUpcycledMoeBlock.forward` (spec §5 diagram + §5.4 + §5.6; fp32 region, dense residual, expert gather loop per deviation 4, per-expert delta via `torch.utils.checkpoint.checkpoint(_delta_i, tokens, use_reentrant=False)`):

```text
with dense_only -> out = trunk(x); return
xs = x.float()
s   = einsum("btd,noe->btne", xs, observers)               # [B,T,N,d_obs]  stances
sh  = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-6)     # for repulsion
q   = s @ W_q; k = cat([s, struct_e.expand(B,T,N,d_e)], -1) @ W_k
L0  = q @ k.transpose(-1, -2) / sqrt(d_attn)               # [B,T,N,N] second-order attn
A   = softmax(L0, dim=-1)                                  # rows = "who else explains me"
scores = L0.mean(dim=-1)                                   # deviation 2: row-mean
```
  **Pinned fatigue scheme** (spec §5.2 computes `F_t` from hard wins of the current sequence, but greedy *consumes* `F_t` — resolved with a two-pass greedy, no extra persistent state):
```text
prior = - kappa_R * rel_mem.mean(0) - alpha_e * ema_win    # [N] persistent-state priors
mask1, _   = greedy(scores + prior, sh, top_k, lam_r)      # greedy #1: no fatigue
F   = alpha_f * decayed_cumsum(mask1.detach(), gamma_tok)  # [B,T,N] causal within-forward
F   = F / (1 + F.mean(dim=(1,2), keepdim=True))            # batch-normalized §5.2
scores2 = scores + prior - F
mask, votes_hard = greedy(scores2, sh, top_k, lam_r)       # FINAL mask
votes_soft = softmax(scores2, -1)
```
  One extra greedy (k vector steps, ~µs); mask used downstream is always the final one. State buffers stay exactly `ema_win/rel_mem/diag_win_counts` — fatigue needs no buffer because it is recomputed from the current sequence's own causal wins. Comment this block with a reference to spec §5.2.

Then the rest of forward:

```text
w = votes_hard + (votes_soft - votes_soft.detach())        # STE, rows sum to 1
out = trunk_fwd(xs)                                        # dense main path, fp32
for i in range(N):
    sel = mask[..., i] > 0
    if not sel.any(): continue
    d_i = checkpoint(checkpointed expert-delta on xs[sel]) # y_i - dense[sel]
    out[sel] = out[sel] + w[..., i][sel, None] * d_i
out = out.to(x.dtype)
block.last_mask = mask.mean(dim=(0,1))                     # non-persistent buffer
if self.training and not in_recompute():
    with no_grad(): update ema_win(beta), rel_mem(lambda_R from A row-normalized),
                      diag_win_counts += mask.sum((0,1))
return out
```

  Expert delta for gathered tokens `xt [P, hidden]`, expert i: `g = gate_proj(xt) + xt @ lora_A_gate[i].T @ lora_B_gate[i].T` (likewise `up_proj`), `y = down_proj(act(g) * u) + h @ lora_A_down[i].T @ lora_B_down[i].T`; LoRA products in fp32. Return `y - dense_ref[sel]` where `dense_ref` is the trunk output for all tokens (computed once).
  State updates (no_grad): `ema_win = beta*ema + (1-beta)*mask.sum((0,1))/T` — per-expert batch-mean win rate; `rel_mem = lambda_R*rel + (1-lambda_R)*A_rownorm.mean((0,1))` where `A_rownorm = A/A.sum(-1,keepdim=True)`; `diag_win_counts += mask.sum((0,1))` (reset by `reset_autopoietic_state()`, consumed by diagnostics scripts).
- [ ] Extend `__init__.py` exports: `SecondOrderUpcycledMoeBlock`.
- [ ] Run `python -m pytest tests/test_block_ste.py -q` → 8 PASS (then full suite `python -m pytest -q` → 15 PASS).
- [ ] Commit: `"feat: second-order observation MoE block with STE + autopoietic state"`

---

### Task 4: `install.py` — installer, layer discovery, dense-only, reset injection

**Files:**
- Create: `src/ferd_moe/install.py`; Modify: `src/ferd_moe/__init__.py`
- Test: `tests/test_installer.py`, `tests/test_dense_equivalence.py`

**Interfaces:**
- Consumes: `SecondOrderUpcycledMoeBlock` (Task 3).
- Produces:
  - `full_attention_layer_indices(config) -> list[int]` — from `config.layer_types` (`== "full_attention"`) else fallback `(i+1) % config.full_attention_interval == 0`.
  - `find_decoder_layers(model) -> nn.ModuleList` — `model.model.layers` if present; else the *largest* `nn.ModuleList` whose entries expose `.mlp`.
  - `install_second_order_qwen(model, *, target_layers: list[int] | None = None, init_state: dict[int, dict[str, Tensor]] | None = None, **block_kwargs) -> dict` — manifest `{"target_layers": […], "trainable_params": int, "trainable_MB": float, "block_kwargs": {…}}`.
  - `set_dense_only(model, flag: bool) -> None` — recursive on all blocks.
  - Attaches `model.set_autopoietic_reset() -> None` (resets every installed block's state buffers).
  - Consumed by scripts (Tasks 6, 8, 9).

**Steps:**

- [ ] Write `tests/test_installer.py`. Fixture: `SynthQwen` in `conftest.py` — `SimpleNamespace(config=SimpleNamespace(num_hidden_layers=8, hidden_size=128, intermediate_size=256, layer_types=["linear_attention","linear_attention","linear_attention","full_attention"]*2), model=nn.ModuleList([8 × nn.Module with .mlp=SynthMLP()]))`. Tests:
  - `test_full_attention_indices_from_layer_types` → `[3, 7]`.
  - `test_full_attention_indices_fallback_interval` — config with `layer_types=None, full_attention_interval=4, num_hidden_layers=33` → `[3,7,11,…,31]`.
  - `test_installer_wraps_only_targets`: `install_second_order_qwen(m)` → layers 3,7 are `SecondOrderUpcycledMoeBlock`, others untouched; second call raises `RuntimeError`.
  - `test_trainable_set_is_exact`: manifest numbers match manual recount; trainable params == exactly `observers` (+ any `lora_*`/`struct_e` with `requires_grad`) of the 2 blocks; `W_q/W_k` and trunk params have `requires_grad=False` and count into frozen total.
  - `test_reset_injection`: mutate buffers, call `m.set_autopoietic_reset()`, assert zeroed on both blocks.
- [ ] Write `tests/test_dense_equivalence.py` (spec T1 row 4): mini SynthQwen, float32: `y0 = model(x)`; install (no init_state → B=0); `model.set_dense_only(True)`; `y1 = model(x)` → `torch.equal(y1, y0)` bitwise; `set_dense_only(False)` → `allclose(y2, y0, atol=1e-4)` (delta-zero path); install with random `lora_B_gate` state → output changes (`not allclose atol=1e-3`) proving the path is live.
- [ ] Run both → FAIL.
- [ ] Implement `install.py`. Key logic (freeze list from spec §7):

```python
def _is_trainable_param(name: str) -> bool:
    return name.startswith(("observers", "lora_"))   # struct_e is a buffer; W_q/W_k excluded
```

Installer per layer L: assert not already wrapped → build block with `hidden_size/intermediate_size` read from `getattr(model.config, "text_config", model.config)` → `layer.mlp = block` → if `init_state`: `block.apply_init(init_state[L])`. Then global freeze pass over `model.named_parameters()` (name tail checked against `_is_trainable_param` only for parameters whose module is a `SecondOrderUpcycledMoeBlock`). Manifest built from the actual `p.requires_grad` result. `set_dense_only` via `model.modules()` isinstance filter.
- [ ] Run → 8 PASS (both files). Full suite → 23 PASS.
- [ ] Commit: `"feat: in-place installer, target-layer discovery, freeze manifest"`

---

### Task 5: `svd_init.py` — SVD band init + struct embeddings + artifact I/O

**Files:**
- Create: `src/ferd_moe/svd_init.py`; Modify: `src/ferd_moe/__init__.py`
- Test: `tests/test_init_orthogonal.py`

**Interfaces:**
- Consumes: `SecondOrderUpcycledMoeBlock.apply_init` (Task 3).
- Produces:
  - `build_layer_init(weights: dict[str, Tensor], *, num_experts: int, rank: int, layer: int, init_scale: float = 0.1, d_e: int = 64, seed_base: int = 1_000_003, q: int | None = None) -> dict[str, Tensor]` — `weights` keys `gate_proj/up_proj/down_proj` (2-D `[out, in]`); returns `{f"experts.{i}.{proj}.{A|B}", "struct_e"}` with shapes per Task 3; `A [r, in]` rows orthonormal, `B [out, r]` with `s_init` baked in (deviation 3).
  - `orthogonality_report(state: Mapping[str, Tensor], rank: int) -> dict[str, float]` — `{"max_abs_dev": float, per projection: float}` from `A@Aᵀ − I` and cross-band `A_i@A_jᵀ`.
  - `save_init(out_stem: Path, per_layer: dict[int, dict[str, Tensor]], manifest: dict) -> Path` — writes `<stem>.safetensors` (flat keys `L{layer}.{key}`, fp32) + `<stem>.json` manifest; returns safetensors path.
  - `load_init(path: Path) -> tuple[dict[int, dict[str, Tensor]], dict]`.
  - `fetch_layer_weights(source: str, layer: int, *, repo: str = "Qwen/Qwen3.8-27B") -> dict[str, Tensor]` — local dir or hub id; resolves the three mlp tensors via `model.safetensors.index.json` (`model.language_model.layers.{L}.mlp.{proj}.weight`), loads via `safetensors` mmap. Stream/HTTP-range variant `fetch_layer_weights_stream(repo, layer)` adapted from `scripts/preflight_qwen38_3090.py::_locate_shard/_stream_tensor_from_hub` (copy; do not modify preflight).

**Steps:**

- [ ] Write failing `tests/test_init_orthogonal.py` (`d=64, i=96, N=4, r=8, q=32` fixed generator):

```python
def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"gate_proj": torch.randn(96, 64, generator=g),
            "up_proj":   torch.randn(96, 64, generator=g),
            "down_proj": torch.randn(64, 96, generator=g)}
```

  - `test_band_rows_orthonormal`: every `A_i,proj @ A_i,projᵀ ≈ I` atol 1e-5.
  - `test_cross_band_disjoint`: `A_i,p @ A_j,pᵀ ≈ 0` (i≠j) same atol.
  - `test_delta_reconstructs_q_band_projection`: `Σ_i B_i @ A_i / init_scale ≈ U[:, :q] diag(S) V[:, :q]ᵀ` from `torch.svd_lowrank(W, q)` (atol 1e-3·‖W‖F) — exact band reconstruction, no leakage.
  - `test_init_scale_baked_into_B_only`: doubling `init_scale` doubles `max|B|` per band, `A` bitwise unchanged.
  - `test_struct_e_normalized_with_seeded_reprojection`: `struct_e [N, 64]`, `‖e_i‖₂ = 1 ± 1e-6`; same `layer`+seeds → identical; different `layer` → different draws (seed_base + layer·3 + proj index).
  - `test_save_load_roundtrip_and_apply_init`: `save_init(tmp/init, {7: state}, {"rank": 8})` → `load_init` tensors bitwise-equal + manifest fields; `block.apply_init(state)` copies loras + struct_e bitwise.
- [ ] Run → FAIL.
- [ ] Implement `svd_init.py` (algorithm = spec §6 with deviation-3 split): per projection W fp32: `U,S,V = svd_lowrank(W, q=N*r)`; band i = `slice(i*r, (i+1)*r)`; `A_i = V_band.T.contiguous()` → `[r, in]`; `B_i = U_band * S_band` (broadcast column-scale, `[out, r]`), then `B_i *= init_scale`. struct_e: aligned side is `intermediate_size` for all three projections (gate/up: rows of `U`, dim=`W.shape[0]`; down: rows of `V`, dim=`W.shape[1]`); `G = torch.randn(dim, d_e, generator=torch.Generator().manual_seed(seed_base + layer*3 + p_idx))`, `p_idx`: gate=0, up=1, down=2; `e_i += Σ_{k∈band} √S_k · (Gᵀ @ vec_k)`; L2-normalize rows. `apply_init` key→param mapping is an explicit dict: `{"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}` → `lora_A_{tail}` / `lora_B_{tail}`; plus `struct_e`.
- [ ] Run → 6 PASS; full suite green.
- [ ] Commit: `"feat: SVD spectral-band LoRA init + struct embeddings + artifact I/O"`

---

### Task 6: `svd_init_qwen38.py` — one-time init artifact on real weights (spec T2)

**Files:**
- Create: `scripts/svd_init_qwen38.py`
- Modify: none (uses `ferd_moe.svd_init` only)

**Interfaces:**
- Consumes: `build_layer_init`, `orthogonality_report`, `save_init`, `fetch_layer_weights` (Task 5).
- Produces: `runs/init/init_N{n}_r{r}.safetensors` + `.json` manifest; `runs/init/init_report.json`; `runs/init/init_stances.png` (cosine heatmap; `pip install matplotlib` in this task). Consumed by Task 8 (`--init`).

**Steps:**

- [ ] `python -m pip install matplotlib` (record `pip install -e ".[dev]"` alternative).
- [ ] Implement CLI: `--checkpoint C:/Users/fredn/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0 --layers <auto from config.full_attention_interval via fetch or explicit csv> --n 8 --r 16 --q default n*r --init-scale 0.1 --out-dir runs/init`. Per layer: `fetch_layer_weights` → `build_layer_init` → `orthogonality_report`; `assert report["max_abs_dev"] < 1e-4` per layer else abort nonzero. Manifest JSON: `{model, layers, n, rank, q, init_scale, seed_base, sigma_top: {layer: [σ_1..σ_q]}, orthogonality_max_dev: {layer: x}}`. Report: struct cosine matrix → heatmap PNG (N=8×8) + JSON matrix; per-projection Δ spectrum top-5 per expert.
- [ ] Smoke: `python scripts/svd_init_qwen38.py --layers 3` → exit 0; artifact contains layer 3; report written.
- [ ] Full: `python scripts/svd_init_qwen38.py` (16 layers, ≈5 min CPU) → `init_N8_r16.safetensors`; **acceptance:** all 16 orthogonality dev < 1e-4; PNG shows off-diagonal cosines well below 0.3 (spec §6). Log the max off-diagonal value.
- [ ] Commit: `"feat: SVD init artifact script for Qwen3.8-27B full-attention layers"` (+ commit the small `init_report.json` only if < 100 KB; `runs/` stays ignored).

---

### Task 7: `diagnostics.py` — specialization metrics

**Files:**
- Create: `src/ferd_moe/diagnostics.py`; Modify: `src/ferd_moe/__init__.py`
- Test: `tests/test_diagnostics.py`

**Interfaces:**
- Produces (pure functions; scripts pass aggregated tensors):
  - `normalized_entropy(win_counts: Tensor [N]) -> float` — `H(counts/Σcounts)/log2 N`; counts sum 0 → `0.0`.
  - `max_win_share(win_counts: Tensor [N]) -> float`
  - `mean_pairwise_cosine(stances: Tensor [N, d]) -> float` — mean off-diagonal pairwise cosine, rows normalized internally.
  - `spectral_norm(R: Tensor [N, N]) -> float`
  - `per_layer_metrics(block) -> dict` — `{"win_counts": Tensor, "H": float, "max_share": float, "ema_win": Tensor, "rel_mem_spec": float}` from block buffers (`diag_win_counts`, `rel_mem`).
- Consumed by Task 8 (per-step JSONL log) and Task 9 (heatmap/gate reports).

**Steps:**

- [ ] Write failing `tests/test_diagnostics.py`: uniform counts `[5]*4` → H≈1.0; one-hot → 0.0; sum-0 → 0.0; `max_win_share([1,3,0,0]) == 0.75`; identical stance rows → cos 1.0±1e-6; orthonormal rows → |cos| ≤ 1e-6; `spectral_norm([[0,1],[1,0]]) ≈ 1.0`; `per_layer_metrics` key set + reads a real Task-3 block after one training-mode forward (win_counts nonzero).
- [ ] Run → FAIL. Implement (~40 lines). Run → PASS; commit `"feat: specialization diagnostics (entropy, stance cosine, spectral norm)"`.

---

### Task 8: `train_qwen38_3090.py` — QLoRA + STE training on the 3090

**Files:**
- Create: `scripts/train_qwen38_3090.py`

**Interfaces:**
- Consumes: `install_second_order_qwen`, `ferd_moe.autopoietic.ckpt_context`, `load_init`, `diagnostics.per_layer_metrics`, `normalized_entropy`, `mean_pairwise_cosine`.
- Produces: `runs/train/adapters.pt` — `{"manifest": {…}, "blocks": {layer_idx: {name: Tensor for every block-owned *parameter* (observers, W_q, W_k, lora_*) + struct_e}}}`; autopoietic buffers (`ema_win`, `rel_mem`, `diag_win_counts`, `last_mask`) are **never** saved (spec §8). Plus `runs/train/log.jsonl`, `runs/data/wikitext2_train_1024.pt`.

**Steps:**

- [ ] Implement CLI: `--checkpoint --init runs/init/init_N8_r16.safetensors --steps 500 --seq 1024 --accum 16 --lr-adapter 1e-4 --lr-observer 5e-4 --warmup 0.03 --save-every 100 --out runs/train [--seq-fallback 512]`. Structure:
  1. Env line before torch import (Global Constraints).
  2. Model load per Global Constraints (bnb NF4, `dtype=torch.bfloat16`, `attn_implementation="sdpa"`); assert quantization is live: `assert "Linear4bit" in str(type(model.model.layers[3].mlp.gate_proj))` (bitsandbytes 0.50 class; if upstream renames, assert `"bitsandbytes" in str(type(...))`).
  3. `install_second_order_qwen(model, init_state=load_init(args.init)[0], num_experts=n, rank=r, …from manifest)`; assert manifest target layers == `[3,7,…,63]` (16).
  4. Data: `load_dataset("wikitext", "wikitext-2-raw-v1", split="train")`; join doc rows with `\n\n`; tokenize; pack exact `seq`-length rows; cache tensor at `runs/data/wikitext2_train_1024.pt` (shape check + rebuild on seq change). Batch = rows cycling (no epoch concept needed for ≤500 steps).
  5. `model.set_autopoietic_reset()` once.
  6. `model.enable_input_require_grads()` then `model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False, "context_fn": ferd_moe.autopoietic.ckpt_context})` (exact 5.23 API; verified this session).
  7. Optimizer: `bitsandbytes.optim.AdamW8bit` with groups `[{"params": lora_params, "lr": lr_adapter}, {"params": observer_params, "lr": lr_observer}]`; cosine LR `LambdaLR` with warmup fraction.
  8. Loop (bf16 autocast NOT used — model params bf16 already; loss = built-in causal LM loss, fp32 inside): forward `model(input_ids=ids, labels=ids)` → `loss/accum` → backward; per accum window: grad-norm check `isfinite` else skip+log; step+zero; no reset inside the loop — `ê`/`R` are cross-call persistent state (spec §5.3), so the run zeroes them once at start (step 5) and only a deterministic eval pass resets (§5.5). Log per step JSONL: `{step, loss, lr, win_counts_mean[H per layer flattened], H_mean, max_share_mean, ema_max, R_spec_mean}` via `per_layer_metrics` across blocks; peak VRAM `torch.cuda.max_memory_allocated()` in the step-1 and every-50th line.
  9. Save adapters per Interfaces (every `--save-every` + final); phase-end `torch.cuda.empty_cache()`.
- [ ] Smoke on GPU (desktop 3090 use closed — otherwise abort with clear message from `nvidia-smi` check? No: just try; OOM → guidance message to rerun with `--seq 512`): `python scripts/train_qwen38_3090.py --steps 5` → exit 0; `log.jsonl` has 5 lines with all keys; `adapters.pt` exists; peak VRAM < 22.5 GB (log value; if OOM at seq 1024, rerun smoke with `--seq 512` — fallback path is legitimate, record which).
- [ ] **Guard assertions in smoke run** (print to stdout): recompute counter — wrap: after step, `sum(b.diag_win_counts)` > 0 and equals mask sums recorded (single write). Keep as stdout `assert`s, they're free.
- [ ] Commit: `"feat: QLoRA+STE training script for RTX 3090"`

---

### Task 9: `eval_ppl_qwen38.py` — PPL matrix, determinism, heatmaps, gates (spec §9.1, T1 row 7, T3)

**Files:**
- Create: `scripts/eval_ppl_qwen38.py`

**Interfaces:**
- Consumes: everything above; `adapters.pt` from Task 8; `set_dense_only` (Task 4).
- Produces: `runs/eval/ppl_<config>.json` per config; `runs/eval/summary.json` + stdout table; heatmaps `runs/eval/util_layer{L}.png` (N-per-layer utilization from `last_mask` hooks) + `runs/eval/rel_mem.png`; `DETERMINISM PASS` line; nonzero exit on failed gate.

**Steps:**

- [ ] Implement CLI: `--checkpoint --adapters runs/train/adapters.pt --seq 2048 --seq-fallback 1024 --configs baseline,dense,full --wikitext --c4-tokens 65536 --out runs/eval`. Single-process order (one model load, pinned): load NF4 → run `baseline` on the **uninstalled** model → `install_second_order_qwen` → `set_dense_only(True)` + run `dense` → load `adapters.pt` (`param.copy_()` every saved tensor: observers, W_q, W_k, lora_*, struct_e — the file holds **no** autopoietic buffers, Task 8 interfaces) + `set_dense_only(False)` + run `full`. Data: WikiText-2 `test`, C4 streaming `en` validation first `--c4-tokens` tokens; sharded PPL (`Σ NLL / Σ tokens` in fp64) at `--seq`; `torch.cuda.empty_cache()` between phases; `model.set_autopoietic_reset()` + `torch.manual_seed(20261120)` before **each** pass. Determinism: run `full` twice → fp64 total NLL compared with `==` → print `DETERMINISM PASS` else exit 1.
- [ ] Gates (computed from `full`-config hooks + optional `--train-log runs/train/log.jsonl`): print table `config × dataset → PPL`; compare `full` vs `dense`/`baseline` (`≤ +0.15`); from train log if given: final-100-step mean `H ≥ 0.85` (the logged `H_mean` is ALREADY normalized by log₂N — uniform = exactly 1.0), `max_share ≤ 0.50`; from hooks: mean pairwise stance cosine per layer ≤ 0.3 (spec §9 gate; cosine from `observers`-derived stances over one probe batch). Write `summary.json` with pass/fail per gate; exit nonzero if any fail.
- [ ] Run matrix on GPU (desktop closed): `python scripts/eval_ppl_qwen38.py --configs baseline,dense --seq 2048` first — **record baseline PPL** (expected WikiText-2 ≈ 6–8 for this class). Then `--configs full` with an `--adapters` file from smoke (5 steps). Verify: `DETERMINISM PASS`; summary written; utilization heatmaps exist. Gates will legitimately be red at 5 steps — that's the functional check, not the success criterion.
- [ ] T3 acceptance run: `python scripts/train_qwen38_3090.py --steps 50` (≈minutes; monitor step-1 VRAM, kill on OOM → `--seq 512`) then full matrix with those adapters + gate report. Long follow-up: `--steps 500` run overnight is the real gate — **ask the user before launching** (hours-long GPU hold).
- [ ] Commit: `"feat: PPL eval matrix + determinism + specialization heatmaps"`

---

## Review Focus (what reviewers must check, per task)

1. **Recompute correctness (Tasks 2, 3, 8):** autopoietic buffers written **exactly once per step** even with `activation_checkpointing_enable` on the real model — the `in_recompute()` guard must wrap *only* state writes, never STE math; `ckpt_context` is passed through `activation_checkpointing_kwargs`.
2. **Eval purity (Tasks 3, 9):** eval passes mutate only `last_mask` (non-persistent); repeated passes bitwise-deterministic; `ema_win/rel_mem/diag_win_counts` loaded-free and zeroed before eval.
3. **dtype boundaries (Task 3):** trunk (bf16/NF4) never upcast by block code; block internals fp32; output dtype == input dtype. A leaked `.float()` on trunk params raises or corrupts quantization — check `block.forward` touches only `x` and its own tensors.
4. **Degenerate inputs (Tasks 1, 3):** `k=0`/`k>N` raise; `T=1`; padded/variable batch rows per-token invariant; all-equal scores/stances tie-break deterministically.
5. **Installer misuse (Task 4):** second install raises; freeze manifest numbers equal an independent recount; target layers exactly `[3,7,…,63]` from `layer_types`.
6. **Init artifact integrity (Tasks 5, 6):** orthonormal rows bitwise-verified; band reconstruction exact for the q-band projection; `s_init` nowhere else in the forward; `seed_base` derivable from manifest for full reproducibility.
