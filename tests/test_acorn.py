"""Unit tests T1-T8 from the ACORN implementation spec v3.0."""

import math
import os

import numpy as np
import pytest
import torch

from agent import (
    ACORNGroup,
    Agent,
    GVF_GAMMAS,
    Transition,
    compute_n_step_targets,
    kwta,
    kwta_indices,
)


def make_agent(tmp_path, **kw):
    kw = dict(kw)
    kw.setdefault("device", "cpu")
    kw.setdefault("log_enabled", 0)
    seed = kw.pop("seed", 0)
    total_frames = kw.pop("total_frames", 10000)
    return Agent(str(tmp_path), seed, 18, total_frames, **kw)


def zero_obs():
    return np.zeros((210, 160, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# T1 shapes
# ---------------------------------------------------------------------------

def test_t1_shapes(tmp_path):
    agent = make_agent(tmp_path)
    obs = np.random.default_rng(0).integers(0, 256, size=(210, 160, 3), dtype=np.uint8)
    inp, _ = agent._preprocess(obs)
    assert inp.shape == (2, 84, 84)
    z = agent._conv_forward(inp)
    assert z.shape == (3200,)
    s, idx = kwta(z, agent.k)
    assert int((s != 0).sum().item()) == agent.k
    x = s @ agent.groups["W"].w
    out = x @ agent.groups["U"].w
    assert x.shape == (128,)
    assert out.shape == (30,)
    assert agent.groups["W"].w.shape == (3200, 128)
    assert agent.groups["U"].w.shape == (128, 30)
    for name in agent.group_names:
        grp = agent.groups[name]
        for attr in ("w", "beta", "h", "mu", "sq"):
            assert getattr(grp, attr).shape == grp.w.shape, (name, attr)


# ---------------------------------------------------------------------------
# T2 k-WTA
# ---------------------------------------------------------------------------

def test_t2_kwta_exact_and_ties():
    z = torch.randn(3200)
    s, idx = kwta(z, 60)
    assert s.shape == (3200,)
    assert int((s == 1.0).sum().item()) == 60
    assert torch.all((s == 0.0) | (s == 1.0))
    assert int((s != 0).sum().item()) == 60

    equal = torch.zeros(3200)
    s1, idx1 = kwta(equal, 60)
    s2, idx2 = kwta(equal, 60)
    assert torch.equal(idx1, idx2)
    assert torch.equal(s1, s2)
    assert int(s1.sum().item()) == 60
    # lowest-index deterministic tie-break
    assert idx1.tolist() == list(range(60))


# ---------------------------------------------------------------------------
# T3 no NaN / Inf after 10k random-gradient steps incl. zero stretches
# ---------------------------------------------------------------------------

def test_t3_stability_10k_steps():
    torch.manual_seed(0)
    grp = ACORNGroup("tiny", (32, 8), torch.device("cpu"))
    for step in range(10000):
        if 1000 <= step < 3000 or 6000 <= step < 6500:
            g = torch.zeros(32, 8)
        else:
            g = torch.randn(32, 8)
        grp.acorn_step(g, phi2=torch.ones(32, 8))
        if step % 100 == 0:
            for t in (grp.w, grp.beta, grp.h, grp.mu, grp.sq):
                assert torch.isfinite(t).all(), f"non-finite at step {step}"
    for t in (grp.w, grp.beta, grp.h, grp.mu, grp.sq):
        assert torch.isfinite(t).all()


# ---------------------------------------------------------------------------
# T4 sign test: linear regression with ACORN vs fixed-step SGD
# ---------------------------------------------------------------------------

def test_t4_sign_linear_regression():
    torch.manual_seed(1)
    d = 12
    # 6 informative constant inputs (target weight 1) + 6 zero-mean noisy
    # inputs (true weight 0).  The noisy weights have no consistent gradient;
    # the informative ones do -> heterogeneous learned alpha.
    w_true = torch.zeros(d)
    w_true[:6] = 1.0
    target_y = float(w_true[:6].sum().item())
    gen = torch.Generator().manual_seed(3)

    grp = ACORNGroup("reg", (d,), torch.device("cpu"), alpha0=1e-3,
                     eta_theta=0.03, lam=1e-2, kappa=1.0, zeta=1e-5)
    with torch.no_grad():
        grp.w.zero_()
    w_sgd = torch.zeros(d)

    steps = 3000
    for _ in range(steps):
        x = torch.cat([torch.ones(6), torch.randn(6, generator=gen)])
        pred = float((grp.w.detach() * x).sum().item())
        delta = target_y - pred
        g = delta * x
        grp.acorn_step(g, phi2=x * x)
        # fixed-step SGD at the same alpha0
        p_s = float((w_sgd * x).sum().item())
        d_s = target_y - p_s
        w_sgd += 1e-3 * d_s * x

    eval_gen = torch.Generator().manual_seed(99)
    xs = torch.cat([torch.ones(256, 6), torch.randn(256, 6, generator=eval_gen)], dim=1)
    err_acorn = float(((xs @ grp.w.detach() - target_y) ** 2).mean().item())
    err_sgd = float(((xs @ w_sgd - target_y) ** 2).mean().item())
    init_err = target_y ** 2
    assert err_acorn < init_err * 0.05, (err_acorn, init_err)
    assert err_acorn < err_sgd, (err_acorn, err_sgd)
    assert math.isfinite(err_acorn) and math.isfinite(err_sgd)
    # weight-flipping shape: heterogeneous learned step sizes
    alpha = torch.exp(grp.beta)
    assert alpha.max().item() / max(1e-12, alpha.min().item()) > 2.0
    assert torch.isfinite(grp.w).all() and torch.isfinite(grp.beta).all()


# ---------------------------------------------------------------------------
# T5 gate behaviour: noise -> low hot fraction, consistent +1 -> high
# ---------------------------------------------------------------------------

def test_t5_gate_behaviour():
    torch.manual_seed(2)
    grp = ACORNGroup("gate", (2000,), torch.device("cpu"),
                     lam=1e-2, kappa=1.0, use_gate=True)
    noise_hot = []
    for _ in range(1200):
        g = torch.randn(2000)
        grp.acorn_step(g)
        noise_hot.append(float(grp.last_hot.float().mean().item()))
    noise_frac = float(np.mean(noise_hot[700:]))
    assert noise_frac < 0.15, noise_frac

    const_hot = []
    for _ in range(1200):
        g = torch.ones(2000)
        grp.acorn_step(g)
        const_hot.append(float(grp.last_hot.float().mean().item()))
    const_frac = float(np.mean(const_hot[700:]))
    assert const_frac > 0.5, const_frac


# ---------------------------------------------------------------------------
# T6 boundaries + first frame
# ---------------------------------------------------------------------------

def _tr(reward=0.0, boundary=False, eoe1=False, eoe2=False, eoe3=False, diff=0.5, proj=(0.0, 0.0, 0.0)):
    return Transition(
        inp=torch.zeros(2, 84, 84), top_idx=torch.arange(60), action=0,
        reward=reward, boundary=boundary, eoe1=eoe1, eoe2=eoe2, eoe3=eoe3,
        diff_mean=diff, proj_targets=proj,
    )


def test_t6_boundaries_and_first_frame(tmp_path):
    agent = make_agent(tmp_path)
    obs = zero_obs()
    a0 = agent.frame(obs, 0.0, 0)
    assert isinstance(a0, int) and 0 <= a0 < 18
    # first frame diff channel equals img channel (img_prev == 0)
    inp, _ = agent._preprocess(np.full((210, 160, 3), 255, dtype=np.uint8))
    assert torch.allclose(inp[1], inp[0])

    out_next = torch.zeros(30)
    out_next[:18] = 5.0
    out_next[18:] = 0.25

    # eoe 2 => boundary, no bootstrap
    Gq, Gg = compute_n_step_targets([_tr(reward=2.0, boundary=True, eoe2=True)], out_next, 0.99)
    assert abs(Gq - 2.0) < 1e-6
    assert abs(Gg[0] - 2.0) < 1e-6

    # eoe 3 => boundary, no bootstrap
    Gq3, _ = compute_n_step_targets([_tr(reward=3.0, boundary=True, eoe3=True)], out_next, 0.99)
    assert abs(Gq3 - 3.0) < 1e-6

    # eoe 1 => NOT truncated, bootstrap is included
    Gq1, _ = compute_n_step_targets([_tr(reward=1.0, boundary=False, eoe1=True)], out_next, 0.99)
    assert abs(Gq1 - (1.0 + 0.99 * 5.0)) < 1e-6

    # boundary in the second transition truncates after accumulating up to it
    trs = [_tr(reward=1.0), _tr(reward=2.0, boundary=True, eoe2=True), _tr(reward=3.0)]
    Gq2, Gg2 = compute_n_step_targets(trs, out_next, 0.99)
    expected = 1.0 + 0.99 * 2.0
    assert abs(Gq2 - expected) < 1e-6
    assert abs(Gg2[0] - 1.0) < 1e-6          # gamma=0.0 head
    assert abs(Gg2[3] - expected) < 1e-6     # gamma=0.99 head


# ---------------------------------------------------------------------------
# T7 no-leak ordering: update must not alter action returned on step t
# ---------------------------------------------------------------------------

def test_t7_no_leak_update_after_action(tmp_path):
    rng = np.random.default_rng(7)
    obs_seq = [rng.integers(0, 256, size=(210, 160, 3), dtype=np.uint8) for _ in range(10)]
    rew_seq = [float(i % 3) for i in range(10)]

    a = make_agent(tmp_path / "a", seed=5, n_step=3, kappa=0.0)
    b = make_agent(tmp_path / "b", seed=5, n_step=3, kappa=0.0)
    # first 12 frames: decisions at 0,4,8; updates begin at frame 12 (t=3)
    for f in range(12):
        obs = obs_seq[f % len(obs_seq)]
        r = rew_seq[f % len(rew_seq)]
        aa = a.frame(obs, r, 0)
        ab = b.frame(obs, r, 0)
        assert aa == ab

    # disable the update on b only; action at frame 12 must still match
    b._update_transition = lambda *args, **kwargs: None
    obs = obs_seq[2]
    action_a = a.frame(obs, 1.0, 0)
    action_b = b.frame(obs, 1.0, 0)
    assert action_a == action_b
    # sanity: update actually changed a's weights, not b's
    assert not torch.allclose(a.groups["W"].w, b.groups["W"].w)
    assert torch.allclose(b.groups["W"].w, b.groups["W"].w)


# ---------------------------------------------------------------------------
# T8 determinism: same seed => same first 1000 actions
# ---------------------------------------------------------------------------

def test_t8_determinism(tmp_path):
    rng = np.random.default_rng(123)
    obs_seq = [rng.integers(0, 256, size=(210, 160, 3), dtype=np.uint8) for _ in range(50)]
    rew_seq = [float(i % 4) for i in range(1000)]
    eoe_seq = [3 if (i + 1) % 400 == 0 else 0 for i in range(1000)]

    a = make_agent(tmp_path / "a", seed=42)
    b = make_agent(tmp_path / "b", seed=42)
    actions_a, actions_b = [], []
    for f in range(1000):
        obs = obs_seq[f % len(obs_seq)]
        actions_a.append(a.frame(obs, rew_seq[f], eoe_seq[f]))
        actions_b.append(b.frame(obs, rew_seq[f], eoe_seq[f]))
    assert actions_a == actions_b
    assert torch.allclose(a.groups["W"].w, b.groups["W"].w)
    assert torch.allclose(a.groups["U"].w, b.groups["U"].w)
