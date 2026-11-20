import contextlib, pytest, torch, torch.nn as nn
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
    # The region must save something for backward (hence `w`): torch 2.11 skips
    # recomputation outright for a region that saves nothing (a `x * 2.0` body
    # runs its forward exactly once), which would make the guard untested.
    calls = {"normal": 0, "replay": 0}
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.eye(4))
        def forward(self, x):
            calls["replay" if in_recompute() else "normal"] += 1
            return x @ self.w
    x = torch.randn(4, 4, requires_grad=True)
    y = checkpoint.checkpoint(M(), x, use_reentrant=False, context_fn=ckpt_context)
    y.sum().backward()
    assert calls["replay"] == 1     # the backward replay really happened
    assert calls["normal"] == 1     # would be 2 without the guard

def test_guard_needs_ckpt_context_wired_in():
    # Negative control: same guarded module without context_fn writes twice,
    # because the replay is indistinguishable from a fresh forward pass.
    calls = {"n": 0}
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.eye(4))
        def forward(self, x):
            if not in_recompute():
                calls["n"] += 1
            return x @ self.w
    x = torch.randn(4, 4, requires_grad=True)
    y = checkpoint.checkpoint(M(), x, use_reentrant=False)
    y.sum().backward()
    assert calls["n"] == 2

# --- edge cases ---------------------------------------------------------------

def _loop_ref(m, gamma):
    """Reference F[t] = gamma*F[t-1] + m[t] (same recurrence as test 1)."""
    ref = torch.zeros_like(m)
    for t in range(m.shape[1]):
        ref[:, t] = (gamma * ref[:, t - 1] if t else 0.0) + m[:, t]
    return ref

def test_chunk_boundaries_at_chunk_plus_minus_one():
    # T = chunk±1 exercises a lone full chunk + a 1-token carry chunk both ways.
    g = torch.Generator().manual_seed(3)
    for T in (1, 511, 512, 513, 1023):
        m = (torch.rand(1, T, 2, generator=g) < 0.4).float()
        for chunk in (512, 1):      # chunk=1 -> pure carry path, no in-chunk cumsum
            out = decayed_cumsum(m, 0.99, chunk=chunk)
            assert torch.allclose(out, _loop_ref(m, 0.99), atol=1e-4), (T, chunk)

def test_all_zero_mask_gives_exactly_zero_fatigue():
    m = torch.zeros(2, 700, 3)
    assert torch.equal(decayed_cumsum(m, 0.99, chunk=512), torch.zeros(2, 700, 3))

def test_requested_chunk_is_capped_for_fp32_safety():
    # Uncapped, gamma**-20000 == inf in fp32; the internal 1024 cap keeps it finite.
    g = torch.Generator().manual_seed(4)
    m = (torch.rand(1, 20000, 1, generator=g) < 0.3).float()
    out = decayed_cumsum(m, 0.99, chunk=10**6)
    assert torch.isfinite(out).all()
    assert torch.equal(out, decayed_cumsum(m, 0.99, chunk=1024))

def test_invalid_shapes_and_gamma_raise():
    m = (torch.rand(1, 8, 2) < 0.5).float()
    with pytest.raises(ValueError):
        decayed_cumsum(m[:, 0], 0.99)          # [B, N] would broadcast silently
    with pytest.raises(ValueError):
        decayed_cumsum(m.bool(), 0.99)         # integer out would truncate to 0/1
    with pytest.raises(ValueError):
        decayed_cumsum(m, 0.99, chunk=0)
    with pytest.raises(ValueError):
        decayed_cumsum(m, 1.5)                 # growing weights -> overflow

def test_recompute_depth_is_a_counter_not_a_flag():
    # Nested checkpoint regions: leaving the inner recompute must not clear the
    # flag while the outer replay is still running (else state writes double up).
    fwd, rec_outer = ckpt_context()
    _, rec_inner = ckpt_context()
    with fwd:                      # the forward context must not trip the guard
        assert not in_recompute()
    assert not in_recompute()
    with rec_outer:
        assert in_recompute()
        with rec_inner:
            assert in_recompute()
        assert in_recompute()      # would already be False with a bool flag
    assert not in_recompute()

def test_guard_resets_even_when_recompute_raises():
    _, rec = ckpt_context()
    with contextlib.suppress(RuntimeError):
        with rec:
            assert in_recompute()
            raise RuntimeError("simulated backward failure")
    assert not in_recompute()
