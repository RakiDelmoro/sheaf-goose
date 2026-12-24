"""Tests for the shared ACORN-PS architecture and new algorithm components."""

import numpy as np
import torch

from agent import ACORNGroup, Agent, compute_n_step_targets, Transition


def make_ps(tmp_path, **overrides):
    kw = dict(
        device="cpu",
        log_enabled=0,
        diagnostics=0,
        conv_channels=[32, 64, 64],
        hidden_width=256,
        num_gvf=0,
        k=120,
        layer_norm=1,
        leaky_relu=0.01,
        head_activation=1,
        normalize_obs=1,
        reward_scale=1,
        use_spr=1,
        spr_dim=32,
        spr_scale=0.1,
        evidence_gate=1,
        evidence_prior_var=1e-2,
        evidence_sample_prior=50.0,
        target_network=1,
        conv_trust_region=1,
    )
    kw.update(overrides)
    return Agent(str(tmp_path), 0, 18, 1000, **kw)


def test_acorn_ps_shapes_and_zero_gvf(tmp_path):
    agent = make_ps(tmp_path)
    assert tuple(agent.groups["conv1"].w.shape) == (32, 2, 3, 3)
    assert tuple(agent.groups["conv2"].w.shape) == (64, 32, 3, 3)
    assert tuple(agent.groups["conv3"].w.shape) == (64, 64, 3, 3)
    assert tuple(agent.groups["W"].w.shape) == (6400, 256)
    assert tuple(agent.groups["U"].w.shape) == (256, 18)
    assert agent.feat_dim == 6400
    assert agent.out_dim == 18
    assert agent.num_gvf == 0
    # zero-GVF target helper must return an empty list, not 12 stale heads
    tr = Transition(
        inp=torch.zeros(2, 84, 84), top_idx=torch.arange(120), action=0,
        reward=1.0, boundary=False, eoe1=False, eoe2=False, eoe3=False,
        diff_mean=0.0, proj_targets=(0.0, 0.0, 0.0),
    )
    gq, gvf = compute_n_step_targets([tr], torch.zeros(18), 0.99, num_gvf=0)
    assert gvf == []
    assert np.isfinite(gq)


def test_acorn_ps_forward_spr_and_no_nonfinite(tmp_path):
    agent = make_ps(tmp_path, use_gate=0)
    before = [p.detach().clone() for p in agent.spr_proj.parameters()]
    obs = np.zeros((210, 160, 3), dtype=np.uint8)
    for f in range(60):
        action = agent.frame(obs, float(f % 20 == 0), 0)
        assert 0 <= action < 18
    assert any(not torch.equal(a, b) for a, b in
               zip(before, [p.detach() for p in agent.spr_proj.parameters()]))
    for grp in agent.groups.values():
        for tensor in (grp.w, grp.beta, grp.h, grp.mu, grp.sq):
            assert torch.isfinite(tensor).all()


def test_evidence_gate_requires_and_uses_activity():
    grp = ACORNGroup(
        "ev", (8,), torch.device("cpu"), kappa=0.1, use_gate=True,
        evidence_gate=True, evidence_prior_var=1e-4, evidence_sample_prior=2.0,
    )
    active = torch.zeros(8, dtype=torch.bool)
    active[0] = True
    g = torch.zeros(8)
    g[0] = 1.0
    for _ in range(80):
        grp.acorn_step(g, active_mask=active)
    assert bool(grp.last_hot[0].item()) is True
    assert bool(grp.last_hot[1].item()) is False
    assert torch.isfinite(grp.w).all()
