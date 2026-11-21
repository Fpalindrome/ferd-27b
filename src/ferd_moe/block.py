"""Second-order observation MoE: greedy stance-repulsion top-k + the block itself.

`greedy_stance_repulsion` implements spec §5.2 selection; `SecondOrderUpcycledMoeBlock`
wraps a frozen dense MLP and adds the full §5 pipeline (observer stances, second-order
attention, priors, two-pass token fatigue, STE-weighted LoRA expert deltas, and the
autopoietic state with its §5.3 update clock).
"""

from collections.abc import Mapping
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter
from torch.utils import checkpoint

from .autopoietic import decayed_cumsum, in_recompute


def greedy_stance_repulsion(
    scores: Tensor,
    stances_l2: Tensor,
    k: int,
    lam_r: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Router-free greedy top-k selection with stance-repulsion (spec §5.2).

    Vectorized over ``(B, T)``; the only loop runs ``k`` times (no Python loop
    over tokens).  Repeatedly takes the argmax of ``scores + penalty``, records
    the pick in the hard mask, then pushes down every expert whose stance is
    cosine-redundant with the picked one: ``penalty -= lam_r * cos(Ŝ, Ŝ_j)``.

    Args:
        scores: ``[B, T, N]`` fp32 expert logits (priors already added).
        stances_l2: ``[B, T, N, d]`` L2-row-normalized observer stances.
        k: number of experts to select, ``1 <= k <= N``.
        lam_r: redundancy-penalty weight (spec §11 default 1.0).

    Returns:
        ``(mask, votes_hard)``: ``mask`` is ``[B, T, N]`` float 0/1 with exactly
        ``k`` ones per token (ties broken deterministically by lowest index);
        ``votes_hard`` is ``softmax(scores + penalty)`` renormalized over the
        selected experts, exactly zero elsewhere.
    """
    if scores.dim() != 3:
        raise ValueError(f"scores must be [B, T, N]; got {tuple(scores.shape)}")
    N = scores.shape[-1]
    if not 1 <= k <= N:
        raise ValueError(f"k must be in [1, N={N}], got {k}")
    if stances_l2.dim() != 4 or stances_l2.shape[:3] != scores.shape:
        # A mis-shaped stance tensor would broadcast against [B, T, N] instead
        # of raising, silently scoring the wrong experts.
        raise ValueError(
            f"stances_l2 must be [B, T, N, d] matching scores "
            f"{tuple(scores.shape)}; got {tuple(stances_l2.shape)}"
        )
    idx = torch.arange(N, device=scores.device, dtype=scores.dtype)
    penalty = torch.zeros_like(scores)
    mask = torch.zeros_like(scores)
    for _ in range(k):
        # -1e-9*idx: deterministic lowest-index tie-break.  Already-picked
        # experts are pushed far below any real score so each token always
        # gains a distinct expert (mask.sum(-1) == k).
        cand = scores + penalty - 1e-9 * idx - 1e9 * mask
        oh = F.one_hot(cand.argmax(dim=-1), N).to(scores.dtype)
        mask = mask + oh
        picked = (stances_l2 * oh.unsqueeze(-1)).sum(-2)          # [B, T, d]
        cos = (stances_l2 @ picked.unsqueeze(-1)).squeeze(-1)     # [B, T, N]
        penalty = penalty - lam_r * cos
    votes = torch.softmax(scores + penalty, dim=-1) * mask
    return mask, votes / votes.sum(-1, keepdim=True).clamp_min(1e-12)


class SecondOrderUpcycledMoeBlock(torch.nn.Module):
    """Router-free second-order-observation MoE over a frozen dense MLP (spec §5).

    Replaces ``layers[i].mlp``; ``trunk`` (children ``gate_proj``/``up_proj``/
    ``down_proj``/``act_fn``) is wrapped, never modified, and always runs as the
    dense main path.  All block-owned math is fp32 (deviation: LoRA ``A``/``B``
    stored fp32 too); the trunk runs in the *input* dtype so a bf16/NF4 trunk
    stays untouched, and the result is cast back to ``x.dtype``.

    Expert deltas are branch-form LoRA on the trunk reconstruction (§5.6), each
    one gradient-checkpointed; experts are dispatched by a Python loop over
    ``N`` with per-token masked gather, so at most ``k`` deltas exist at a time
    (deviation 4 — never materializes ``[N, T, intermediate]``).

    State: ``ema_win`` (ê), ``rel_mem`` (the raw R — §5.4's prior renormalizes it
    to unit max, the buffer itself keeps the scale), ``diag_win_counts`` and
    ``struct_e`` are persistent buffers, written only in training mode and only
    outside a recompute (§5.3 clock rule), so a ``state_dict`` round-trip
    preserves them.
    ``last_mask``, ``last_mask_wins`` and the prior snapshot are non-persistent:
    the first two are diagnostics written on *every* forward (deviation 7) — the
    per-expert win *rate* and that same forward's exact integer winner count,
    which is what the train loop's win-count guard consumes — the last exists so
    the selection prior is the state as of the *start* of the step, which keeps an
    activation-checkpointed replay of this forward bitwise reproducible.
    """

    # artifact key projection -> LoRA parameter infix (`experts.0.gate_proj.A`)
    _PROJ_TO_LORA = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}

    def __init__(
        self,
        trunk: torch.nn.Module,
        *,
        num_experts: int,
        rank: int,
        hidden_size: int,
        intermediate_size: int,
        d_obs: int = 64,
        d_attn: int = 64,
        d_e: int = 64,
        top_k: int = 2,
        lam_r: float = 1.0,
        alpha_f: float = 0.05,
        alpha_e: float = 0.05,
        kappa_R: float = 0.25,
        gamma_tok: float = 0.99,
        beta: float = 0.999,
        lambda_R: float = 0.99,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k must be in [1, N={num_experts}], got {top_k}")
        self.trunk = trunk
        self.num_experts = num_experts
        self.rank = rank
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.d_obs = d_obs
        self.d_attn = d_attn
        self.d_e = d_e
        self.top_k = top_k
        self.lam_r = lam_r
        self.alpha_f = alpha_f
        self.alpha_e = alpha_e
        self.kappa_R = kappa_R
        self.gamma_tok = gamma_tok
        self.beta = beta
        self.lambda_R = lambda_R
        self._dense_only = False

        N, r = num_experts, rank
        # Observer heads O_i: x -> stance (§5.1)
        self.observers = Parameter(
            torch.randn(N, d_obs, hidden_size) * (0.02 / hidden_size**0.5)
        )
        # Fixed random features for the second-order attention (§5, deviation 6:
        # never trained — §7's freeze list names only observers + LoRA).
        self.W_q = Parameter(
            torch.randn(d_obs, d_attn) * (0.02 / d_obs**0.5), requires_grad=False
        )
        self.W_k = Parameter(
            torch.randn(d_obs + d_e, d_attn) * (0.02 / (d_obs + d_e) ** 0.5),
            requires_grad=False,
        )
        # LoRA experts, branch form (§5.6); zeros => identity at construction.
        self.lora_A_gate = Parameter(torch.zeros(N, r, hidden_size))
        self.lora_B_gate = Parameter(torch.zeros(N, intermediate_size, r))
        self.lora_A_up = Parameter(torch.zeros(N, r, hidden_size))
        self.lora_B_up = Parameter(torch.zeros(N, intermediate_size, r))
        self.lora_A_down = Parameter(torch.zeros(N, r, intermediate_size))
        self.lora_B_down = Parameter(torch.zeros(N, hidden_size, r))

        # Autopoietic state (§5.3/§5.4) — persistent, saved in checkpoints.
        self.register_buffer("struct_e", torch.zeros(N, d_e))
        self.register_buffer("ema_win", torch.zeros(N))
        self.register_buffer("rel_mem", torch.zeros(N, N))
        # Cumulative integer win counts.  fp32, but only ever holds whole
        # numbers, so each element is exact up to 2**24 = 16,777,216.  A single
        # expert can win at most once per token, so its train500 worst case is
        # 500 x 16 x 1023 = 8.18M; the binding quantity is the train loop's
        # guard summing all experts (16.37M at the end of train500), which fits
        # 2**24 with a ~512-step budget at seq 1024.  Hence that guard compares
        # exact integers.
        self.register_buffer("diag_win_counts", torch.zeros(N))
        # Hard mask of the last forward, written on *every* forward including
        # eval (deviation 7): diagnostics-only, not autopoietic state.
        self.register_buffer("last_mask", torch.zeros(N), persistent=False)
        # The same forward's wins as exact integers ([N], sum over batch/time),
        # the unrounded counterpart of ``last_mask``.  Non-persistent for the
        # same reason, and written by the same write site: a checkpointed replay
        # overwrites both with bit-identical values, never a stale one (dev 7).
        self.register_buffer("last_mask_wins", torch.zeros(N), persistent=False)
        # Prior snapshot at the start of the current step (see `forward`): not
        # state, so non-persistent — it exists only to make a checkpointed
        # replay of this forward bitwise-reproducible.
        self.register_buffer("ema_win_prev", torch.zeros(N), persistent=False)
        self.register_buffer("rel_mem_prev", torch.zeros(N, N), persistent=False)

    # -- dense-only switch -----------------------------------------------------

    @property
    def dense_only(self) -> bool:
        return self._dense_only

    def set_dense_only(self, flag: bool) -> None:
        """Bypass experts entirely (bitwise ``trunk(x)``); PPL baseline switch (§9)."""
        self._dense_only = bool(flag)

    def reset_autopoietic_state(self) -> None:
        """Zero ê, R, diag counters (spec §5.5); eval passes call this first."""
        with torch.no_grad():
            self.ema_win.zero_()
            self.rel_mem.zero_()
            self.diag_win_counts.zero_()
            self.ema_win_prev.zero_()
            self.rel_mem_prev.zero_()

    # -- dtype discipline ------------------------------------------------------

    def _apply(self, fn, recurse=True):
        """Keep block-owned tensors fp32 when the model is cast/moved.

        ``model.to(torch.bfloat16)`` must convert the trunk (4-bit/NF4 modules
        cannot be upcast) while the block's math region stays fp32, so the
        device move is applied to our tensors and the dtype coerced back.
        """

        def to_device_keep_fp32(t: Tensor) -> Tensor:
            out = fn(t)
            return out.float() if out.is_floating_point() else out

        super()._apply(to_device_keep_fp32, recurse=False)
        if recurse:
            for child in self.children():
                child._apply(fn)
        return self

    # -- expert deltas (§5.6) --------------------------------------------------

    def _expert_delta(self, i: int, xt: Tensor) -> Tensor:
        """``y_i`` for gathered rows ``xt [P, hidden]`` in the trunk's dtype.

        Base projections run through the frozen trunk (which may be bf16/NF4 and
        so cannot see fp32 input); LoRA products and the SwiGLU recombination run
        in fp32.  The interpolation against the dense output is applied by the
        caller (§5.6), against the *pinned* dense row, never a running sum.
        """
        x32 = xt.float()
        g = self.trunk.gate_proj(xt).float() + (x32 @ self.lora_A_gate[i].T) @ self.lora_B_gate[i].T
        u = self.trunk.up_proj(xt).float() + (x32 @ self.lora_A_up[i].T) @ self.lora_B_up[i].T
        h = self.trunk.act_fn(g) * u
        return self.trunk.down_proj(h.to(xt.dtype)).float() + (h @ self.lora_A_down[i].T) @ self.lora_B_down[i].T

    # -- forward ---------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """[B, T, hidden] -> [B, T, hidden] (spec §5 diagram).

        Replay safety (R6b): the prior snapshot ``ema_win_prev``/``rel_mem_prev``
        is a per-block last-write-wins register, so this block is safe to replay
        only while at most one of its checkpointed forwards is unreversed.
        Interleaved micro-batching (HF ``activation_checkpointing_enable``, which
        reverses each micro-batch before the next) is fine; running *all*
        micro-batch forwards and only then their backwards is NOT — a later
        forward overwrites the snapshot an earlier replay reads.  Equally,
        ``use_reentrant=True`` ignores ``context_fn`` entirely, so ``in_recompute()``
        never trips and autopoietic state is silently double-written.

        ``set_dense_only(True)`` returns ``trunk(x)`` directly, which also skips
        the ``last_mask`` / ``last_mask_wins`` diagnostic writes: both keep their
        previous value.
        """
        if self._dense_only:
            return self.trunk(x)
        if x.dim() != 3:
            raise ValueError(f"expected [B, T, hidden], got {tuple(x.shape)}")
        B, T, hidden = x.shape
        N, k = self.num_experts, self.top_k
        xs = x.float()

        # First-order observation (§5.1) + second-order attention over expert
        # slots: row i asks "who else explains expert i's stance" (§5 diagram).
        s = torch.einsum("btd,ned->btne", xs, self.observers)          # [B,T,N,d_obs]
        sh = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-6)          # Ŝ for §5.2 repulsion
        e = self.struct_e.view(1, 1, N, self.d_e).expand(B, T, N, self.d_e)
        keys = torch.cat([s, e], dim=-1) @ self.W_k
        L0 = (s @ self.W_q) @ keys.transpose(-1, -2) / self.d_attn**0.5
        A = torch.softmax(L0, dim=-1)                                  # -> relational memory
        scores = L0.mean(dim=-1)          # deviation 2: row-mean N×N -> N

        # Pinned two-pass greedy (§5.2 + §5.3): fatigue F_t is built from the
        # *current sequence's own* hard wins, yet greedy is what produces those
        # wins — so F_t is recomputed rather than stored.  Pass 1 selects with
        # persistent priors only; its mask feeds the causal decayed fatigue;
        # Pass 2 is the FINAL selection.  The extra greedy costs k vector steps.
        # The prior must be the state as of the *start* of this step: the live
        # buffers are written at the end of the forward, and an activation-
        # checkpointed region re-runs this forward during backward — reading the
        # live buffers there would change the mask relative to the forward that
        # saved the activations (torch raises CheckpointError on the mismatch),
        # so the selection reads these non-persistent shadows instead.
        if not in_recompute():
            self.ema_win_prev.copy_(self.ema_win)
            self.rel_mem_prev.copy_(self.rel_mem)
        # §5.4: the popularity prior reads the UNIT-MAX renormalized memory
        # R̂ = R / max(R.max(), ε) — the prior depends on R's *shape*, not on how
        # much attention mass the run has accumulated so far (raw colmeans grow
        # with R.max, so a longer run would silently get a stronger prior).  The
        # buffer itself stays the raw λ_R EMA, so a checkpoint round-trip keeps
        # the scale.  ε-clamped: an untrained layer has R == 0 and gets prior 0.
        rel_hat = self.rel_mem_prev / self.rel_mem_prev.max().clamp_min(1e-12)
        prior = -self.kappa_R * rel_hat.mean(0) - self.alpha_e * self.ema_win_prev
        mask1, _ = greedy_stance_repulsion(scores + prior, sh, k, self.lam_r)
        fatigue = self.alpha_f * decayed_cumsum(mask1.detach(), self.gamma_tok)
        fatigue = fatigue / (1 + fatigue.mean(dim=(1, 2), keepdim=True))  # §5.2 scaling
        scores2 = scores + prior - fatigue
        mask, votes_hard = greedy_stance_repulsion(scores2, sh, k, self.lam_r)
        votes_soft = torch.softmax(scores2, dim=-1)

        # STE (§5.4): hard routing forward, soft gradient backward, so gradients
        # reach every observer even when it loses the selection.  Rows sum to 1.
        w = votes_hard + (votes_soft - votes_soft.detach())

        out = self.trunk(x).float().reshape(-1, hidden)                # dense main path
        # §5.6: every delta interpolates its row against the PINNED dense output,
        # never against the running sum.  With k > 1 a chained `(y_i - out)` target
        # makes expert j see expert i's contribution and scales its gradient by
        # Π(1 - w_i).  The clone is cheap: it replaces the k gathered copies torch
        # would otherwise save for backward.
        dense_ref = out.clone()
        mask_flat, w_flat = mask.reshape(-1, N), w.reshape(-1, N)
        x_flat = x.reshape(-1, hidden)
        for i in range(N):
            sel = mask_flat[:, i] > 0                                  # deviation 4 gather
            if not bool(sel.any()):
                continue
            y_i = checkpoint.checkpoint(
                partial(self._expert_delta, i), x_flat[sel], use_reentrant=False
            )
            out[sel] = out[sel] + w_flat[sel, i, None] * (y_i - dense_ref[sel])

        # Wins of *this* forward as exact integers ([N], summed over batch and
        # time; batch is 1 in the train loop).  Computed once and consumed twice:
        # the rounded ``last_mask`` diagnostic and the autopoietic update below,
        # so the count the train loop's guard sees is exactly the count that aged
        # the state.  A checkpointed replay recomputes both bit-identically.
        wins = mask.detach().sum(dim=(0, 1))
        self.last_mask = mask.detach().mean(dim=(0, 1))                # dev 7: every forward
        self.last_mask_wins = wins                                     # the exact counterpart
        if self.training and not in_recompute():                       # §5.3 clock rule
            with torch.no_grad():
                self.ema_win.mul_(self.beta).add_((1 - self.beta) * wins / T)
                A_rownorm = A.detach() / A.detach().sum(-1, keepdim=True).clamp_min(1e-6)
                self.rel_mem.mul_(self.lambda_R).add_(
                    (1 - self.lambda_R) * A_rownorm.mean(dim=(0, 1))
                )
                self.diag_win_counts.add_(wins)
        return out.reshape(B, T, hidden).to(x.dtype)

    # -- init artifact loading (Task 5) ----------------------------------------

    def _init_targets(self) -> dict[str, Tensor]:
        """Destination views for :meth:`apply_init`, keyed by artifact key.

        Each ``experts.{i}.…`` key maps to the *i-th slice* of the stacked LoRA
        parameter — not the whole tensor, which would let the last expert
        overwrite all the others.
        """
        want: dict[str, Tensor] = {}
        for i in range(self.num_experts):
            for proj, lora in self._PROJ_TO_LORA.items():
                for ab in ("A", "B"):
                    want[f"experts.{i}.{proj}.{ab}"] = getattr(self, f"lora_{ab}_{lora}")[i]
        want["struct_e"] = self.struct_e
        return want

    def apply_init(self, state: Mapping[str, Tensor]) -> None:
        """Load ``experts.{i}.{gate_proj|up_proj|down_proj}.{A|B}`` + ``struct_e``.

        Exact-key and shape-checked, all-or-nothing: a key set for a different
        ``(N, rank, hidden, intermediate)`` would silently leave experts at zero
        or, worse, load a transposed band, so both mismatches are hard errors.
        """
        want = self._init_targets()
        missing, unexpected = sorted(set(want) - set(state)), sorted(set(state) - set(want))
        if missing or unexpected:
            raise ValueError(
                f"apply_init key mismatch: missing={missing} unexpected={unexpected}"
            )
        for key, dst in want.items():
            if tuple(state[key].shape) != tuple(dst.shape):
                raise ValueError(
                    f"apply_init[{key}]: expected {tuple(dst.shape)}, got {tuple(state[key].shape)}"
                )
        with torch.no_grad():
            for key, dst in want.items():
                dst.copy_(state[key].to(dtype=dst.dtype, device=dst.device))
