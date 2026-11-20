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
    # Scores are O(1) so they compete with the λ_r·cos penalty (spec §5.2/§11:
    # λ_r=1.0 bounds the penalty to |cos|≤1; ruling R4).
    s = torch.tensor([[[1.0, 0.9, 0.0, -1.0]]])
    e = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])  # [N, d]
    st = e / e.norm(dim=-1, keepdim=True)
    st = st.view(1, 1, *st.shape)  # [B, T, N, d]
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
