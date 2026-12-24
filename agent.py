"""ACORN on the GMAtari / Atari benchmark harness.

Single-stream, batch-size-1, no replay.  See README.md for the protocol and the
falsification criteria.  The harness owns the environment and calls frame() on
every 60 Hz emulator frame.
"""

import csv
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

try:
    from atari_bench import BenchmarkAgent
except ImportError:  # allow importing from the repo root outside the harness cwd
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "atari_benchmark"))
    from atari_bench import BenchmarkAgent


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------

def _as_bool(v, default=False):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v).strip().lower() in ("1", "true", "yes", "on", "y")


def _as_int(v, default):
    if v is None or v == "":
        return default
    return int(float(v))


def _as_float(v, default):
    if v is None or v == "":
        return default
    return float(v)


def _flatten_kwargs(kwargs):
    return {str(k).lstrip("_"): v for k, v in kwargs.items()}


def kwta_indices(z, k):
    """Deterministic top-k indices; ties go to the lowest index."""
    if k >= z.numel():
        return torch.arange(z.numel(), device=z.device, dtype=torch.long)
    # stable descending sort gives a deterministic tie-break by original index
    return torch.argsort(z.detach(), descending=True, stable=True)[:k]


def kwta(z, k, mask_idx=None, ste=False):
    """Return (s, idx). Forward value is exactly a 0/1 mask with k ones.

    With ste=True the forward value is still exactly the mask, while the
    gradient wrt z is the selected mask (straight-through k-WTA).
    """
    idx = kwta_indices(z, k) if mask_idx is None else mask_idx
    mask = torch.zeros_like(z)
    mask[idx] = 1.0
    if ste:
        s = mask * (z - z.detach() + 1.0)
    else:
        s = mask
    return s, idx


def bilinear_resize_gray(rgb_uint8):
    """rgb uint8 [210,160,3] -> gray float32 [84,84] in [0,1]."""
    # compute on the caller's torch device via from_numpy on CPU then move is
    # done by the agent; this helper is device agnostic (takes a tensor or numpy)
    if isinstance(rgb_uint8, np.ndarray):
        x = torch.from_numpy(rgb_uint8)
    else:
        x = rgb_uint8
    x = x.float()
    gray = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]) / 255.0
    img = F.interpolate(gray.unsqueeze(0).unsqueeze(0), size=(84, 84), mode="bilinear", align_corners=False)[0, 0]
    return img


def _layer_norm_sample(x, eps=1e-8):
    """Per-sample LayerNorm (no batch/running statistics)."""
    mean = x.mean()
    var = (x - mean).pow(2).mean()
    return (x - mean) / torch.sqrt(var + eps)


def _sparse_densities(group_shapes, target_sparsity):
    """ERK-style layer densities matching the Stream-X sparse_init recipe."""
    infos = []
    for name, shape in group_shapes.items():
        if len(shape) == 4:
            out_c, in_c, kh, kw = shape
            fan_in = in_c
            fan_out = out_c + kh + kw
            count = int(np.prod(shape))
            row_width = in_c * kh * kw
        else:
            fan_in, fan_out = int(shape[0]), int(shape[1])
            count = fan_in * fan_out
            row_width = fan_in
        infos.append((name, fan_in, fan_out, count, row_width))
    total = sum(i[3] for i in infos)
    target_nonzeros = (1.0 - target_sparsity) * total
    dense = set()
    remaining = set(infos)
    epsilon = 0.0
    while remaining:
        dense_nonzeros = sum(i[3] for i in dense)
        sum_fans = sum(i[1] + i[2] for i in remaining)
        epsilon = (target_nonzeros - dense_nonzeros) / max(sum_fans, 1e-12)
        new_dense = [i for i in remaining if epsilon * (i[1] + i[2]) / i[3] >= 1.0]
        if not new_dense:
            break
        dense.update(new_dense)
        remaining.difference_update(new_dense)
    densities = {}
    for info in infos:
        name, fan_in, fan_out, count, row_width = info
        density = 1.0 if info in dense else epsilon * (fan_in + fan_out) / count
        densities[name] = (max(0.0, min(density, 1.0)), row_width)
    return densities


def _apply_sparse_init_to_tensor(w, row_width, density, seed):
    """Uniform fan-in init with per-output-unit sparse masks (deterministic)."""
    shape = tuple(w.shape)
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=bool)
    with torch.no_grad():
        if w.ndim == 4:
            out_c = shape[0]
            rows = shape[1] * shape[2] * shape[3]
            keep = max(1, int(round(density * rows)))
            mask2 = mask.reshape(out_c, rows)
            for c in range(out_c):
                idx = rng.choice(rows, size=keep, replace=False)
                mask2[c, idx] = True
        else:
            fan_in, fan_out = shape
            keep = max(1, int(round(density * fan_in)))
            for c in range(fan_out):
                idx = rng.choice(fan_in, size=keep, replace=False)
                mask[idx, c] = True
        scale = math.sqrt(1.0 / max(1, row_width))
        w.uniform_(-scale, scale)
        m = torch.from_numpy(mask).to(w.device)
        w.mul_(m)


# ---------------------------------------------------------------------------
# ACORN parameter group
# ---------------------------------------------------------------------------

class ACORNGroup:
    """One learnable weight tensor with ACORN's five state tensors."""

    def __init__(self, name, shape, device, *, alpha0=1e-3, eta_theta=0.03,
                 lam=1e-2, kappa=1.0, eta_overshoot=0.1, zeta=1e-5,
                 alpha_min=1e-7, alpha_max=1e-1, use_gate=True, meta=True,
                 overshoot=True, evidence_gate=False, evidence_prior_var=1e-2,
                 evidence_sample_prior=50.0):
        self.name = name
        self.shape = tuple(shape)
        self.device = device
        self.alpha0 = float(alpha0)
        self.beta0 = math.log(self.alpha0)
        self.beta_lo = math.log(float(alpha_min))
        self.beta_hi = math.log(float(alpha_max))
        self.eta_theta = float(eta_theta)
        self.lam = float(lam)
        self.kappa = float(kappa)
        self.eta_overshoot = float(eta_overshoot)
        self.zeta = float(zeta)
        self.use_gate = bool(use_gate)
        self.meta = bool(meta)
        self.use_overshoot = bool(overshoot)
        self.evidence_gate = bool(evidence_gate)
        self.evidence_prior_var = float(evidence_prior_var)
        self.evidence_sample_prior = float(evidence_sample_prior)

        self.w = torch.nn.Parameter(
            torch.randn(self.shape, device=device, dtype=torch.float32) * 0.01
        )
        self.beta = torch.full(self.shape, self.beta0, device=device, dtype=torch.float32)
        self.h = torch.zeros(self.shape, device=device, dtype=torch.float32)
        self.mu = torch.zeros(self.shape, device=device, dtype=torch.float32)
        self.sq = torch.zeros(self.shape, device=device, dtype=torch.float32)
        self.act_mu = torch.zeros(self.shape, device=device, dtype=torch.float32)
        self.act_sq = torch.zeros(self.shape, device=device, dtype=torch.float32)
        self.act_n = torch.zeros(self.shape, device=device, dtype=torch.float32)

        self.last_t_snr = None
        self.last_hot = None
        self.last_alpha = None

    def diagnostics(self, g, active_mask=None, kappa_scale=1.0):
        """Update whole-tensor EMAs and recompute gate diagnostics."""
        with torch.no_grad():
            lam = self.lam
            self.mu.mul_(1.0 - lam).add_(g, alpha=lam)
            self.sq.mul_(1.0 - lam).addcmul_(g, g, value=lam)
            if self.evidence_gate:
                active = torch.ones_like(g, dtype=torch.bool) if active_mask is None else active_mask
                af = active.float()
                self.act_mu.add_(af * (g - self.act_mu), alpha=lam)
                self.act_sq.add_(af * (g * g - self.act_sq), alpha=lam)
                self.act_n.add_(af)
                var = torch.clamp(self.act_sq - self.act_mu * self.act_mu, min=1e-16)
                sd = torch.sqrt(var + self.evidence_prior_var / (self.act_n + 1.0))
                t_snr = torch.abs(self.act_mu) / sd
                t_snr = t_snr * torch.sqrt(self.act_n / (self.act_n + self.evidence_sample_prior))
                hot = (t_snr >= self.kappa * kappa_scale) & active if self.use_gate else active
            else:
                var = torch.clamp(self.sq - self.mu * self.mu, min=1e-16)
                sd = torch.sqrt(var)
                t_snr = torch.abs(self.mu) / sd
                hot = t_snr >= self.kappa * kappa_scale if self.use_gate else torch.ones_like(t_snr, dtype=torch.bool)
                if active_mask is not None:
                    hot = hot & active_mask
            self.last_t_snr = t_snr
            self.last_hot = hot
            self.last_alpha = torch.exp(self.beta)
        return t_snr, hot
 
    def acorn_step(self, g, phi2=None, overshoot_fn=None, active_mask=None,
                   kappa_scale=1.0):
        """Apply one ACORN update using g = sum_h lambda_h delta_h phi_h."""
        with torch.no_grad():
            # --- meta step size: uses old sq and old h (exact spec order) ---
            z = g * self.h
            theta = self.eta_theta / (torch.sqrt(self.sq) + 1e-8)
            beta_cand = torch.clamp(self.beta + theta * z, self.beta_lo, self.beta_hi)
            if self.meta and self.zeta > 0.0:
                beta_cand = (1.0 - self.zeta) * beta_cand + self.zeta * self.beta0

            # --- gate memory over the WHOLE tensor, every step ---
            t_snr, hot = self.diagnostics(g, active_mask=active_mask,
                                           kappa_scale=kappa_scale)

            # beta updates only on hot synapses
            if self.meta:
                self.beta.copy_(torch.where(hot, beta_cand, self.beta))
            alpha = torch.exp(self.beta)
            alpha_eff = alpha
            if self.use_overshoot and overshoot_fn is not None:
                alpha_eff = overshoot_fn(alpha, hot, phi2)

            if phi2 is None:
                p2 = 1.0
            else:
                p2 = phi2
            w_new = torch.where(hot, self.w + alpha_eff * g, self.w)
            self.w.data.copy_(w_new)
            h_new = torch.where(
                hot,
                torch.relu(self.h * (1.0 - alpha_eff * p2)) + alpha_eff * g,
                self.h,
            )
            self.h.copy_(h_new)
            self.last_alpha = alpha

    @torch.no_grad()
    def stats(self, g=None):
        alpha = self.last_alpha if self.last_alpha is not None else torch.exp(self.beta)
        t = self.last_t_snr if self.last_t_snr is not None else torch.zeros_like(self.beta)
        hot = self.last_hot if self.last_hot is not None else torch.zeros_like(self.beta, dtype=torch.bool)

        if g is None:
            mean_g = torch.zeros((), device=alpha.device, dtype=alpha.dtype)
        else:
            mean_g = g.abs().mean()
        means = torch.stack([
            mean_g, t.mean(), hot.float().mean(), alpha.mean(),
            self.w.detach().abs().mean(),
        ])
        flat = alpha.reshape(-1)
        if flat.numel() > 2048:
            step = max(1, flat.numel() // 2048)
            sample = flat[::step][:2048]
        else:
            sample = flat
        # one transfer per group (means + deterministic alpha sample)
        vals = torch.cat([means, sample]).detach().cpu().tolist()
        m_g, m_t, f_hot, m_a, m_w = vals[:5]
        qs = np.quantile(np.asarray(vals[5:], dtype=np.float32), [0.1, 0.5, 0.9])
        return {
            "mean_abs_g": float(m_g),
            "mean_t_snr": float(m_t),
            "frac_hot": float(f_hot),
            "mean_alpha": float(m_a),
            "median_alpha": float(qs[1]),
            "p10_alpha": float(qs[0]),
            "p90_alpha": float(qs[2]),
            "mean_abs_w": float(m_w),
        }

    @torch.no_grad()
    def quantiles(self, q_count=100):
        """Return quantiles of (t_snr, alpha) for this group (sampled for large groups)."""
        t = self.last_t_snr if self.last_t_snr is not None else torch.zeros_like(self.beta)
        alpha = self.last_alpha if self.last_alpha is not None else torch.exp(self.beta)
        out = []
        for x in (t, alpha):
            flat = x.reshape(-1)
            if flat.numel() > 16384:
                step = max(1, flat.numel() // 16384)
                flat = flat[::step][:16384]
            arr = flat.detach().cpu().numpy()
            out.append(np.quantile(arr, np.linspace(0.0, 1.0, q_count)).tolist())
        return out[0], out[1]


# ---------------------------------------------------------------------------
# n-step target construction (pure helper; also used by T6)
# ---------------------------------------------------------------------------

GVF_GAMMAS = [0.0, 0.5, 0.9, 0.99, 0.999, 0.9, 0.9, 0.9, 0.99, None, None, None]


@dataclass
class Transition:
    inp: torch.Tensor          # [2,84,84]
    top_idx: torch.Tensor      # [k] long
    action: int
    reward: float
    boundary: bool             # any eoe in {2,3} in the 4-frame decision window
    eoe1: bool
    eoe2: bool
    eoe3: bool
    diff_mean: float           # scaled for G7
    proj_targets: tuple        # 3 floats, G9..Q11 direct targets
    was_greedy: bool = True


def compute_n_step_targets(transitions, out_next, gamma, num_actions=18, reward_clip=0.0,
                           num_gvf=12):
    """Compute (target_Q_taken, [12 GVF targets]) for transitions[0].

    For Q heads and GVF 0..8: n-step discounted cumulant + bootstrap from
    out_next at s_{t+n}, unless an eoe in {2,3} occurs inside the window, in
    which case rewards are accumulated to the boundary and bootstrap is 0.
    eoe==1 (life loss) is explicitly NOT a truncation.
    G9..G11 are direct next-state random-projection targets (no bootstrap).
    """
    if len(transitions) == 0:
        raise ValueError("need at least one transition")
    if isinstance(out_next, torch.Tensor):
        out_next_cpu = out_next.detach().cpu()
    else:
        out_next_cpu = torch.as_tensor(out_next, dtype=torch.float32)

    # Q target for the taken action
    gq = 0.0
    disc = 1.0
    truncated = False
    for tr in transitions:
        rw = tr.reward
        if reward_clip > 0.0:
            rw = max(-reward_clip, min(reward_clip, rw))
        gq += disc * rw
        disc *= gamma
        if tr.boundary:
            truncated = True
            break
    if not truncated:
        qnext = out_next_cpu[:num_actions]
        gq += disc * float(qnext.max().item())

    gvf = []
    for h in range(num_gvf):
        if h >= 9:
            gvf.append(float(transitions[0].proj_targets[h - 9]))
            continue
        gh = GVF_GAMMAS[h]
        total = 0.0
        disc = 1.0
        truncated_h = False
        for tr in transitions:
            if h < 5:
                cum = tr.reward
                if reward_clip > 0.0:
                    cum = max(-reward_clip, min(reward_clip, cum))
            elif h == 5:
                cum = 1.0 if tr.eoe1 else 0.0
            elif h == 6:
                cum = 1.0 if tr.eoe2 else 0.0
            elif h == 7:
                cum = tr.diff_mean
            else:  # h == 8
                cum = 1.0 if tr.reward != 0.0 else 0.0
            total += disc * cum
            disc *= gh
            if tr.boundary:
                truncated_h = True
                break
        if not truncated_h:
            total += disc * float(out_next_cpu[18 + h].item())
        gvf.append(float(total))
    return float(gq), gvf


# ---------------------------------------------------------------------------
# agent
# ---------------------------------------------------------------------------

class Agent(BenchmarkAgent):
    """ACORN agent implementing the GMAtari BenchmarkAgent interface."""

    G9_G11_SEED_OFFSET = 12345

    def __init__(self, directory: str, seed: int, num_actions: int,
                 total_frames: int, **kwargs):
        kw = _flatten_kwargs(kwargs)
        self.directory = directory
        self.seed = int(seed)
        self.num_actions = int(num_actions)
        self.total_frames = int(total_frames)
        self.kwargs = dict(kw)

        # deterministic setup
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        # Keep deterministic kernels where it is cheap (cuDNN + cuBLAS workspace
        # set by runner.py).  The global deterministic-algorithms mode forces a
        # slow decomposed bilinear resize; it is not needed for reproducibility
        # of the ops used here on CPU/GPU with the same seed.
        torch.use_deterministic_algorithms(False)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = False
        if torch.cuda.is_available() and hasattr(torch.backends, "cuda"):
            torch.backends.cuda.matmul.allow_tf32 = False
        self.rng = np.random.default_rng(self.seed)
 
        dev = str(kw.get("device", "auto")).lower()
        if dev in ("auto", "none", ""):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif dev.startswith("cuda") and not torch.cuda.is_available():
            print(f"[agent] requested device={dev} but CUDA is unavailable; falling back to cpu")
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(dev)
        print(f"[agent] device={self.device} torch={torch.__version__} cuda_available={torch.cuda.is_available()}")

        # hyperparameters
        self.alpha0 = _as_float(kw.get("alpha0"), 1e-3)
        self.alpha_min = _as_float(kw.get("alpha_min"), 1e-7)
        self.alpha_max = _as_float(kw.get("alpha_max"), 1e-1)
        self.eta_theta = _as_float(kw.get("eta_theta"), 0.03)
        self.lam = _as_float(kw.get("lam"), 1e-2)
        self.kappa = _as_float(kw.get("kappa"), 1.0)
        self.eta_overshoot = _as_float(kw.get("eta_overshoot"), 0.1)
        self.zeta = _as_float(kw.get("zeta"), 1e-5)
        self.gamma = _as_float(kw.get("gamma"), 0.99)
        self.n_step = max(1, _as_int(kw.get("n_step"), 3))
        self.action_repeat = max(1, _as_int(kw.get("action_repeat"), 4))
        self.eps_start = _as_float(kw.get("eps_start"), 1.0)
        self.eps_end = _as_float(kw.get("eps_end"), 0.05)
        self.eps_anneal_decisions = max(1, _as_int(kw.get("eps_anneal_decisions"), 10000))
        self.k = max(1, _as_int(kw.get("k"), 60))
        raw_cc = kw.get("conv_channels", "")
        if isinstance(raw_cc, (list, tuple)):
            self.conv_channels = [int(x) for x in raw_cc]
        elif isinstance(raw_cc, str) and raw_cc.strip():
            self.conv_channels = [int(x) for x in raw_cc.replace("x", ",").split(",") if x.strip()]
        else:
            self.conv_channels = [16, 32, 32]
        if len(self.conv_channels) != 3 or any(c <= 0 for c in self.conv_channels):
            self.conv_channels = [16, 32, 32]
        self.hidden_width = max(1, _as_int(kw.get("hidden_width"), 128))
        self.num_gvf = max(0, _as_int(kw.get("num_gvf"), 12))
        self.out_dim = self.num_actions + self.num_gvf
        self.leaky_slope = _as_float(kw.get("leaky_relu"), 0.0)
        self.head_activation = _as_bool(kw.get("head_activation"), False)
        self.evidence_gate = _as_bool(kw.get("evidence_gate"), False)
        self.evidence_prior_var = _as_float(kw.get("evidence_prior_var"), 1e-2)
        self.evidence_sample_prior = _as_float(kw.get("evidence_sample_prior"), 50.0)
        self.use_spr = _as_bool(kw.get("use_spr"), False)
        self.spr_dim = max(1, _as_int(kw.get("spr_dim"), 128))
        self.spr_scale = _as_float(kw.get("spr_scale"), 0.1)
        self.spr_lr = _as_float(kw.get("spr_lr"), 3e-4)
        self.spr_tau = _as_float(kw.get("spr_tau"), 0.99)
        self.surprise_reopen = _as_bool(kw.get("surprise_reopen"), False)
        self.surprise_window_decisions = max(1, _as_int(kw.get("surprise_window_decisions"), 500))
        self.surprise_kappa_scale = _as_float(kw.get("surprise_kappa_scale"), 0.25)
        self.surprise_threshold = _as_float(kw.get("surprise_threshold"), 2.0)
        self.lambda_q = _as_float(kw.get("lambda_q"), 1.0)
        self.lambda_gvf = _as_float(kw.get("lambda_gvf"), 0.2)
        self.use_gate = _as_bool(kw.get("use_gate"), True)
        self.meta = _as_bool(kw.get("meta"), True)
        self.use_conv = not _as_bool(kw.get("no_conv"), False)
        self.optimizer_mode = str(kw.get("optimizer", "acorn")).lower()
        if self.optimizer_mode not in ("acorn", "adam", "streamq"):
            self.optimizer_mode = "acorn"
        self.conv_optimizer = str(kw.get("conv_optimizer", "acorn")).lower()
        self.normalize_obs = _as_bool(kw.get("normalize_obs"), False)
        self.reward_scale = _as_bool(kw.get("reward_scale"), False)
        self.layer_norm = _as_bool(kw.get("layer_norm"), False)
        self.sparse_init = _as_float(kw.get("sparse_init"), 0.0)
        self.stream_lr = _as_float(kw.get("stream_lr"), 3e-4)
        self.stream_lam = _as_float(kw.get("stream_lam"), 0.8)
        self.stream_beta = _as_float(kw.get("stream_beta"), 0.99995)
        self.stream_gamma = _as_float(kw.get("stream_gamma"), self.gamma)
        self.stream_eps = _as_float(kw.get("stream_eps"), 1e-8)
        self.log_enabled = _as_bool(kw.get("log_enabled"), True)
        self.diag_enabled = _as_bool(kw.get("diagnostics"), False)
        self.conv_trust_region = _as_bool(kw.get("conv_trust_region"), False)
        self.conv_trust_eta = _as_float(kw.get("conv_trust_eta"), 0.05)
        self.conv_w_max = _as_float(kw.get("conv_w_max"), 1.0)
        self.conv_grad_clip = _as_float(kw.get("conv_grad_clip"), 10.0)
        self.g7_scale = _as_float(kw.get("g7_scale"), 10.0)
        self.reward_clip = _as_float(kw.get("reward_clip"), 0.0)
        self.huber_delta = _as_float(kw.get("huber_delta"), 0.0)
        self.use_target_network = _as_bool(kw.get("target_network"), False)
        self.target_sync_decisions = max(1, _as_int(kw.get("target_sync_decisions"), 1000))
        self.target_polyak = _as_float(kw.get("target_polyak"), 0.0)
        self.adam_lr = _as_float(kw.get("adam_lr"), 6e-4)
        self.adam_betas = (0.9, 0.999)
        self.acorn_cycle_frames = _as_int(kw.get("acorn_cycle_frames"), 0)
        names = kw.get("acorn_game_names", kw.get("game_names", ""))
        if isinstance(names, (list, tuple)):
            self.game_names = [str(x) for x in names]
        else:
            self.game_names = [x.strip() for x in str(names).split(",") if x.strip()]
        if not self.game_names and os.path.isfile(os.path.join(directory, "games.txt")):
            try:
                with open(os.path.join(directory, "games.txt")) as fh:
                    # games.txt is the active pool, not necessarily the played
                    # game; only use it when it has a single entry or as fallback
                    self.game_names = [line.strip() for line in fh if line.strip()]
            except OSError:
                self.game_names = []

        # ACORN groups
        self.groups = {}
        self.feat_dim = self.conv_channels[-1] * 100 if self.use_conv else 3200
        group_kw = dict(
            alpha0=self.alpha0, alpha_min=self.alpha_min, alpha_max=self.alpha_max,
            eta_theta=self.eta_theta, lam=self.lam, kappa=self.kappa,
            eta_overshoot=self.eta_overshoot, zeta=self.zeta,
            use_gate=self.use_gate, meta=self.meta,
            evidence_gate=self.evidence_gate,
            evidence_prior_var=self.evidence_prior_var,
            evidence_sample_prior=self.evidence_sample_prior,
        )
        if self.use_conv:
            c0, c1, c2 = self.conv_channels
            self.groups["conv1"] = ACORNGroup("conv1", (c0, 2, 3, 3), self.device, **group_kw)
            self.groups["conv2"] = ACORNGroup("conv2", (c1, c0, 3, 3), self.device, **group_kw)
            self.groups["conv3"] = ACORNGroup("conv3", (c2, c1, 3, 3), self.device, **group_kw)
        self.groups["W"] = ACORNGroup("W", (self.feat_dim, self.hidden_width), self.device, **group_kw)
        self.groups["U"] = ACORNGroup("U", (self.hidden_width, self.out_dim), self.device, **group_kw)
        self.conv_names = [n for n in ("conv1", "conv2", "conv3") if n in self.groups]
        self.group_names = self.conv_names + ["W", "U"]
        if self.sparse_init > 0.0:
            shapes = {n: tuple(self.groups[n].shape) for n in self.group_names}
            densities = _sparse_densities(shapes, self.sparse_init)
            for idx, name in enumerate(self.group_names):
                density, row_width = densities[name]
                _apply_sparse_init_to_tensor(
                    self.groups[name].w.data, row_width, density, self.seed + 9241 + idx
                )
        if self.use_target_network:
            self.target_W = self.groups["W"].w.detach().clone()
            self.target_U = self.groups["U"].w.detach().clone()
        else:
            self.target_W = None
            self.target_U = None

        # Streaming self-predictive representation (SPR) modules.
        self.use_spr = bool(self.use_spr and self.use_conv)
        self.spr_proj = None
        self.spr_model = None
        self.spr_target_proj = None
        self.spr_opt = None
        if self.use_spr:
            def make_proj():
                return torch.nn.Sequential(
                    torch.nn.Linear(self.feat_dim, self.spr_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(self.spr_dim, self.spr_dim),
                ).to(self.device)
            self.spr_proj = make_proj()
            self.spr_target_proj = make_proj()
            self.spr_target_proj.load_state_dict(self.spr_proj.state_dict())
            for p in self.spr_target_proj.parameters():
                p.requires_grad_(False)
            self.spr_model = torch.nn.Sequential(
                torch.nn.Linear(self.spr_dim + self.num_actions, self.spr_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(self.spr_dim, self.spr_dim),
            ).to(self.device)
            self.spr_opt = torch.optim.Adam(
                list(self.spr_proj.parameters()) + list(self.spr_model.parameters()),
                lr=self.spr_lr,
            )

        # Adam optimizers where requested
        self.adam_optimizer = None
        self.conv_adam = None
        if self.optimizer_mode == "adam":
            params = [g.w for g in self.groups.values()]
            self.adam_optimizer = torch.optim.Adam(params, lr=self.adam_lr, betas=self.adam_betas)
        elif self.conv_optimizer == "adam" and self.use_conv:
            params = [self.groups[n].w for n in self.conv_names]
            self.conv_adam = torch.optim.Adam(params, lr=self.adam_lr, betas=self.adam_betas)

        # fixed random projections for G9..G11 (drawn on CPU from seed)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + self.G9_G11_SEED_OFFSET)
        proj = torch.randn(3, self.feat_dim, generator=gen, dtype=torch.float32) / math.sqrt(max(1, self.k))
        self.proj = proj.to(self.device)

        # Stream-X state: online observation/reward normalization and Stream-Q traces
        self._obs_count = 0
        self._obs_mean = torch.zeros((2, 84, 84), device=self.device, dtype=torch.float32)
        self._obs_m2 = torch.zeros_like(self._obs_mean)
        self._reward_trace = 0.0
        self._reward_scale_count = 0
        self._reward_scale_mean = 0.0
        self._reward_scale_m2 = 0.0
        self._stream_trace = {}
        self._stream_maxv = {}
        if self.optimizer_mode == "streamq":
            for name in self.group_names:
                shape = tuple(self.groups[name].shape)
                self._stream_trace[name] = torch.zeros(shape, device=self.device, dtype=torch.float32)
                self._stream_maxv[name] = torch.zeros(shape, device=self.device, dtype=torch.float32)

        # runtime state
        self._frame_idx = 0
        self.decision_step = 0
        self.last_action = 0
        self.img_prev = torch.zeros((84, 84), device=self.device, dtype=torch.float32)

        self._pending = None
        self.buffer = []
        self._interval_reward = 0.0
        self._interval_eoe1 = False
        self._interval_eoe2 = False
        self._interval_eoe3 = False
        self._interval_diff_sum_t = torch.zeros((), device=self.device, dtype=torch.float32)
        self._interval_diff_count = 0
        self._pending_switch_frames = []
        self._reopen_trackers = []
        self._last_update_info = None
        self._last_z = None
        self._surprise_ema = 0.0
        self._surprise_until = -1

        # logging / timing
        self._start_time = time.time()
        self._fps_last_time = self._start_time
        self._fps_last_frame = 0
        self._next_snapshot_frame = 500
        self._log_file = None
        self._log_writer = None
        self._reopen_file = None
        self._reopen_writer = None
        self._hist_file = None
        self._hist_writer = None
        self._fps_file = None
        self._fps_writer = None
        self._log_header = None
        self._log_rows_since_flush = 0

        # Step 0 diagnostics (off unless requested; behavior unchanged when off)
        self._diag_file = None
        self._diag_writer = None
        self._diag_w_file = None
        self._diag_w_writer = None
        self._diag_decisions = 0
        self._diag_w_act_count = torch.zeros(self.feat_dim, device=self.device, dtype=torch.float32)
        self._diag_w_mu = torch.zeros((self.feat_dim, self.hidden_width), device=self.device, dtype=torch.float32)
        self._diag_w_sq = torch.zeros((self.feat_dim, self.hidden_width), device=self.device, dtype=torch.float32)
        self._diag_active_stats = None
        self._diag_next_w_frame = 5000

        if self.log_enabled:
            self._init_logs()
            self._write_notes()

    # ------------------------------------------------------------------
    # encoder / forward
    # ------------------------------------------------------------------

    def _preprocess(self, observation_rgb8):
        obs = torch.from_numpy(np.asarray(observation_rgb8)).to(self.device)
        img = bilinear_resize_gray(obs)
        diff = img - self.img_prev
        self.img_prev = img.detach()
        inp = torch.stack([img, diff], dim=0)
        if self.normalize_obs:
            if self._obs_count == 0:
                self._obs_mean.copy_(inp)
                self._obs_m2.zero_()
                self._obs_count = 1
            elif self._frame_idx % self.action_repeat == 0:
                self._obs_count += 1
                delta = inp - self._obs_mean
                self._obs_mean.add_(delta / self._obs_count)
                self._obs_m2.addcmul_(delta, inp - self._obs_mean)
            if self._obs_count > 1:
                var = self._obs_m2 / (self._obs_count - 1)
            else:
                var = torch.ones_like(self._obs_m2)
            inp = (inp - self._obs_mean) / torch.sqrt(var.clamp_min(0.0) + 1e-8)
        # keep this on-device; syncing once per decision avoids a GPU sync per frame
        diff_mean = diff.abs().mean()
        return inp, diff_mean

    def _conv_forward(self, inp):
        if not self.use_conv:
            return torch.zeros(self.feat_dim, device=self.device, dtype=inp.dtype)
        slope = self.leaky_slope
        def act(t):
            return F.leaky_relu(t, slope) if slope > 0.0 else F.relu(t)
        x = inp.unsqueeze(0)
        x = F.conv2d(x, self.groups["conv1"].w, padding=1)
        if self.layer_norm:
            x = _layer_norm_sample(x)
        x = F.max_pool2d(act(x), 2)
        x = F.conv2d(x, self.groups["conv2"].w, padding=1)
        if self.layer_norm:
            x = _layer_norm_sample(x)
        x = F.max_pool2d(act(x), 2)
        x = F.conv2d(x, self.groups["conv3"].w, padding=1)
        if self.layer_norm:
            x = _layer_norm_sample(x)
        x = F.max_pool2d(act(x), 2)
        return x.flatten()
 
    def _heads_from_s(self, s, W=None, U=None):
        W = self.groups["W"].w if W is None else W
        U = self.groups["U"].w if U is None else U
        x = s @ W
        if self.layer_norm:
            x = _layer_norm_sample(x)
        if self.head_activation:
            x = F.leaky_relu(x, self.leaky_slope) if self.leaky_slope > 0.0 else F.relu(x)
        out = x @ U
        return x, out
 
    def _forward_from_inp(self, inp):
        z = self._conv_forward(inp)
        self._last_z = z.detach()
        s, top_idx = kwta(z, self.k, ste=False)
        x, out = self._heads_from_s(s)
        return s, top_idx, out

    def _current_epsilon(self):
        t = self.decision_step
        if t >= self.eps_anneal_decisions:
            return self.eps_end
        frac = t / float(self.eps_anneal_decisions)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _choose_action(self, q, decision_step=None):
        eps = self._current_epsilon() if decision_step is None else (
            self.eps_end if decision_step >= self.eps_anneal_decisions
            else self.eps_start + (decision_step / float(self.eps_anneal_decisions)) * (self.eps_end - self.eps_start)
        )
        if self.rng.random() < eps:
            return int(self.rng.integers(self.num_actions))
        if isinstance(q, torch.Tensor):
            q = q.detach().cpu().tolist()
        return int(np.argmax(q))

    # ------------------------------------------------------------------
    # learning update
    # ------------------------------------------------------------------

    def _overshoot_U(self, alpha, hot, phi2):
        eta = self.eta_overshoot
        tau = (hot.to(alpha.dtype) * alpha * phi2).sum(dim=0)  # per head column
        tau = tau.clamp_min(1e-30)
        factor = torch.where(tau > eta, eta / tau, torch.ones_like(tau))
        return alpha * factor.unsqueeze(0)

    @torch.no_grad()
    def _collect_group_stats(self, group_grads, sample_size=1024):
        """Collect per-group stats with a single small device->host transfer.

        Large parameter tensors are deterministically stride-sampled for the
        per-decision log (keeps the mandatory per-decision row cheap).  The
        500-frame W histograms and all algorithm state remain exact.
        """
        ng = len(self.group_names)
        parts = []
        lengths = []
        for name in self.group_names:
            grp = self.groups[name]
            alpha = grp.last_alpha if grp.last_alpha is not None else torch.exp(grp.beta)
            t = grp.last_t_snr if grp.last_t_snr is not None else torch.zeros_like(grp.beta)
            hot = grp.last_hot if grp.last_hot is not None else torch.zeros_like(grp.beta, dtype=torch.bool)
            w = grp.w.detach()
            n = w.numel()
            if n > sample_size:
                step = max(1, n // sample_size)
                sl = slice(None, None, step)
                lim = sample_size
            else:
                step = 1
                sl = slice(None)
                lim = n
            g = group_grads.get(name)
            if g is None:
                g_s = torch.zeros(lim, device=self.device, dtype=torch.float32)
            else:
                g_s = g.detach().reshape(-1)[sl][:lim].float()
            parts.extend([
                g_s,
                t.reshape(-1)[sl][:lim].float(),
                hot.reshape(-1)[sl][:lim].float(),
                alpha.reshape(-1)[sl][:lim].float(),
                w.reshape(-1)[sl][:lim].float(),
            ])
            lengths.append(int(lim))

        vals = torch.cat(parts).detach().cpu().numpy()
        stats = {}
        off = 0
        for i, name in enumerate(self.group_names):
            ln = lengths[i]
            g_s, t_s, h_s, a_s, w_s = (vals[off + k * ln: off + (k + 1) * ln] for k in range(5))
            off += 5 * ln
            qs = np.quantile(a_s, [0.1, 0.5, 0.9]) if ln > 0 else (0.0, 0.0, 0.0)
            stats[name] = {
                "mean_abs_g": float(np.abs(g_s).mean()) if ln > 0 else 0.0,
                "mean_t_snr": float(t_s.mean()) if ln > 0 else 0.0,
                "frac_hot": float(h_s.mean()) if ln > 0 else 0.0,
                "mean_alpha": float(a_s.mean()) if ln > 0 else 0.0,
                "median_alpha": float(qs[1]),
                "p10_alpha": float(qs[0]),
                "p90_alpha": float(qs[2]),
                "mean_abs_w": float(np.abs(w_s).mean()) if ln > 0 else 0.0,
            }
        return stats

    def _overshoot_W(self, alpha, hot, phi2):
        eta = self.eta_overshoot
        # tau_h = sum_{i,j} hot[i,j]*alpha[i,j]*s_i^2*u_{j,h}^2
        weighted = hot.to(alpha.dtype) * alpha * self._s2.unsqueeze(1)  # [3200,128]
        col_sum = weighted.sum(dim=0)  # [128]
        u2 = self.groups["U"].w.detach().pow(2)  # [128,30]
        tau_h = col_sum @ u2  # [30]
        max_tau = tau_h.max().clamp_min(1e-30)
        factor = torch.where(max_tau > eta, eta / max_tau, torch.ones_like(max_tau))
        return alpha * factor

    def _conv_trust_overshoot(self, name, g):
        """Trust-region multiplier for a conv group's ACORN update.

        Conv has no closed-form phi_eff, so cap both the per-step relative
        weight update and an absolute update norm.  A separate optional weight
        clamp (applied after the step) prevents any runaway accumulation.
        """
        grp = self.groups[name]
        eta = self.conv_trust_eta
        max_update = self.conv_grad_clip

        def fn(alpha, hot, phi2):
            delta = alpha * hot.to(alpha.dtype) * g
            dnorm = delta.norm()
            wnorm = grp.w.detach().norm().clamp_min(1e-8)
            limit = torch.minimum(
                torch.full_like(dnorm, max_update),
                eta * wnorm,
            )
            factor = torch.where(dnorm > limit, limit / dnorm.clamp_min(1e-30), torch.ones_like(dnorm))
            return alpha * factor

        return fn

    @torch.no_grad()
    def _diag_update_w_support(self, top_idx, g_W):
        """Track active-only W gradient EMA for support-conditioned SNR."""
        if not self.diag_enabled or g_W is None:
            return
        idx = top_idx.detach().long()
        g_rows = g_W.index_select(0, idx).detach().float()
        lam = self.lam
        old_mu = self._diag_w_mu.index_select(0, idx)
        old_sq = self._diag_w_sq.index_select(0, idx)
        new_mu = old_mu * (1.0 - lam) + lam * g_rows
        new_sq = old_sq * (1.0 - lam) + lam * g_rows * g_rows
        self._diag_w_mu.index_copy_(0, idx, new_mu)
        self._diag_w_sq.index_copy_(0, idx, new_sq)
        var = torch.clamp(new_sq - new_mu * new_mu, min=1e-16)
        t_active = torch.abs(new_mu) / torch.sqrt(var)
        flat = t_active.reshape(-1)
        if flat.numel() > 2048:
            step = max(1, flat.numel() // 2048)
            flat = flat[::step][:2048]
        mean = float(flat.mean().item())
        p90 = float(torch.quantile(flat, 0.9).item()) if flat.numel() > 0 else 0.0
        frac = float((flat >= self.kappa).float().mean().item()) if flat.numel() > 0 else 0.0
        self._diag_active_stats = (mean, p90, frac)

    @torch.no_grad()
    def _diag_build_update_info(self, dq_float, dg_list, x_det, group_grads, old):
        sk = math.sqrt(max(1, self.k))
        x_norm = float(x_det.detach().norm().item())
        u_col_norm = self.groups["U"].w.detach().norm(dim=0).cpu().tolist()
        hd = self.huber_delta

        def elem_loss(d):
            a = abs(float(d))
            if hd > 0.0:
                if a <= hd:
                    return 0.5 * a * a
                return hd * (a - 0.5 * hd)
            return 0.5 * a * a

        def grad_mag(d):
            a = abs(float(d))
            return min(a, hd) if hd > 0.0 else a

        q_loss = self.lambda_q * elem_loss(dq_float)
        gvf_losses = [self.lambda_gvf * elem_loss(d) for d in dg_list]
        qW = self.lambda_q * grad_mag(dq_float) * sk * u_col_norm[int(old.action)]
        gvfW = sum(
            self.lambda_gvf * grad_mag(dg_list[h]) * sk * u_col_norm[self.num_actions + h]
            for h in range(self.num_gvf)
        )
        qU = self.lambda_q * grad_mag(dq_float) * x_norm
        gvfU = sum(self.lambda_gvf * grad_mag(dg_list[h]) * x_norm for h in range(self.num_gvf))
        norms = []
        for name in self.group_names:
            gr = group_grads.get(name)
            if gr is None:
                norms.append(0.0)
            else:
                norms.append(float(gr.detach().pow(2).sum().sqrt().item()))
        return {
            "q_loss": q_loss,
            "gvf_loss_sum": sum(gvf_losses),
            "gvf_losses": gvf_losses,
            "q_grad_norm_W": qW,
            "gvf_grad_norm_W": gvfW,
            "q_grad_norm_U": qU,
            "gvf_grad_norm_U": gvfU,
            "grad_norms": dict(zip(self.group_names, norms)),
        }

    @torch.no_grad()
    def _update_target_network(self):
        if not self.use_target_network or self.target_W is None:
            return
        if self.target_polyak > 0.0:
            p = self.target_polyak
            self.target_W.lerp_(self.groups["W"].w.detach(), p)
            self.target_U.lerp_(self.groups["U"].w.detach(), p)
        elif self.decision_step % self.target_sync_decisions == 0:
            self.target_W.copy_(self.groups["W"].w.detach())
            self.target_U.copy_(self.groups["U"].w.detach())

    def _spr_update(self, old, transitions, current_inp):
        """Compute streaming self-predictive latent loss and update its heads.

        The target is a momentum projection of the current dense encoder latent;
        the prediction starts from the oldest transition's dense latent and rolls
        forward through the actions in the n-step ring buffer.  No replay.
        """
        if not self.use_spr or current_inp is None:
            return {}
        with torch.enable_grad():
            z_old = self._conv_forward(old.inp)
            h = self.spr_proj(z_old)
            for tr in transitions:
                oh = F.one_hot(
                    torch.tensor([int(tr.action)], device=self.device, dtype=torch.long),
                    num_classes=self.num_actions,
                ).float().squeeze(0)
                h = self.spr_model(torch.cat([h, oh], dim=-1))
            with torch.no_grad():
                z_cur = self._conv_forward(current_inp)
                target = self.spr_target_proj(z_cur.detach())
            spr_loss = (1.0 - F.cosine_similarity(h, target, dim=0).mean()) * self.spr_scale
            conv_params = [self.groups[n].w for n in self.conv_names]
            head_params = list(self.spr_proj.parameters()) + list(self.spr_model.parameters())
            all_grads = torch.autograd.grad(
                spr_loss, conv_params + head_params,
                allow_unused=True, retain_graph=False,
            )
            conv_grads = {}
            for name, gr in zip(self.conv_names, all_grads[:len(conv_params)]):
                conv_grads[name] = (
                    torch.zeros_like(self.groups[name].w) if gr is None else gr.detach()
                )
            head_grads = all_grads[len(conv_params):]
            self.spr_opt.zero_grad(set_to_none=True)
            for p, gr in zip(head_params, head_grads):
                p.grad = torch.zeros_like(p) if gr is None else gr
            self.spr_opt.step()
            with torch.no_grad():
                tau = self.spr_tau
                for pt, p in zip(self.spr_target_proj.parameters(),
                                 self.spr_proj.parameters()):
                    pt.mul_(1.0 - tau).add_(p, alpha=tau)
        return conv_grads

    def _update_transition(self, old, transitions, out_next, current_inp=None):
        """Compute targets for transitions[0] and apply one ACORN/Adam step."""
        target_q, targets_gvf = compute_n_step_targets(
            transitions, out_next, self.gamma, self.num_actions,
            reward_clip=self.reward_clip, num_gvf=self.num_gvf,
        )

        # Parameters we need gradients for
        if self.optimizer_mode == "adam":
            param_groups = [self.groups[n] for n in self.group_names]
        elif self.conv_adam is not None:
            param_groups = [self.groups[n] for n in self.group_names]
        else:
            param_groups = [self.groups[n] for n in self.group_names]
        params = [g.w for g in param_groups]

        with torch.enable_grad():
            if self.use_conv:
                z = self._conv_forward(old.inp)
                mask = torch.zeros_like(z)
                mask[old.top_idx] = 1.0
                s = mask * (z - z.detach() + 1.0)
            else:
                s = torch.zeros(self.feat_dim, device=self.device, dtype=torch.float32)
                s[old.top_idx] = 1.0
            x, out = self._heads_from_s(s)
 
            tq = torch.tensor(target_q, device=self.device, dtype=torch.float32)
            tg = torch.tensor(targets_gvf, device=self.device, dtype=torch.float32)
            pred_q = out[old.action]
            pred_g = out[self.num_actions:self.out_dim]
            delta_q = tq - pred_q
            delta_g = tg - pred_g
            phi_grads = None
            if self.optimizer_mode == "streamq":
                phi_grads = torch.autograd.grad(
                    pred_q, params, allow_unused=True, retain_graph=True
                )
                phi_grads = [
                    torch.zeros_like(p) if gr is None else gr.detach()
                    for p, gr in zip(params, phi_grads)
                ]
            hd = self.huber_delta
            if hd > 0.0:
                aq = delta_q.abs()
                q_term = torch.where(aq <= hd, 0.5 * delta_q * delta_q, hd * (aq - 0.5 * hd))
                ag = delta_g.abs()
                g_term = torch.where(ag <= hd, 0.5 * delta_g * delta_g, hd * (ag - 0.5 * hd)).sum()
                loss = self.lambda_q * q_term + self.lambda_gvf * g_term
            else:
                loss = 0.5 * self.lambda_q * delta_q.pow(2) + 0.5 * self.lambda_gvf * delta_g.pow(2).sum()
            grads = torch.autograd.grad(loss, params, allow_unused=True,
                                          retain_graph=self.use_spr)
            grads = [torch.zeros_like(p) if gr is None else gr.detach() for p, gr in zip(params, grads)]
            log_vals = torch.cat([
                delta_q.detach().reshape(1), delta_g.detach().reshape(-1), loss.detach().reshape(1)
            ]).cpu().tolist()

        # Streaming predictive gradients are applied to the shared encoder only.
        spr_conv_grads = {}
        if self.use_spr:
            spr_conv_grads = self._spr_update(old, transitions, current_inp)
            for i, name in enumerate(self.group_names):
                if name not in spr_conv_grads:
                    continue
                gr_s = spr_conv_grads[name]
                if self.optimizer_mode == "streamq" and phi_grads is not None:
                    gr_rl = phi_grads[i]
                    denom = gr_rl.pow(2).sum().clamp_min(1e-12)
                    alpha = (gr_s * gr_rl).sum() / denom
                    phi_grads[i] = gr_rl + (gr_s - alpha * gr_rl)
                else:
                    gr_rl = grads[i]
                    denom = gr_rl.pow(2).sum().clamp_min(1e-12)
                    alpha = (gr_s * gr_rl).sum() / denom
                    grads[i] = gr_rl + (gr_s - alpha * gr_rl)
 
        # phi_eff^2 for head groups
        x_det = x.detach()
        s_det = s.detach()
        self._s2 = s_det.pow(2)
        u2sum = self.groups["U"].w.detach().pow(2).sum(dim=1)
        phi2_W = self._s2.unsqueeze(1) * u2sum.unsqueeze(0)
        phi2_U = (x_det.pow(2)).unsqueeze(1).expand_as(self.groups["U"].w)

        stats = {}
        info = {
            "target": target_q,
            "delta_q": float(log_vals[0]),
            "gvf_errors": [float(v) for v in log_vals[1:1 + self.num_gvf]],
            "loss": float(log_vals[-1]),
            "updated": True,
            "stats": stats,
        }
        dq_float = float(log_vals[0])
        dg_list = [float(v) for v in log_vals[1:1 + self.num_gvf]]

        # Surprise-modulated reopening (transient gate relaxation at switches
        # or abrupt TD-target changes).
        kappa_scale = 1.0
        if self.surprise_reopen:
            surp = abs(dq_float)
            if old.eoe3 or (self._surprise_ema > 0.0 and
                            surp > self.surprise_threshold * (self._surprise_ema + 1e-8)):
                self._surprise_until = max(self._surprise_until,
                                           self.decision_step + self.surprise_window_decisions)
            self._surprise_ema = 0.99 * self._surprise_ema + 0.01 * surp
            if self.decision_step <= self._surprise_until:
                kappa_scale = self.surprise_kappa_scale
 
        group_grads = {}
        if self.optimizer_mode == "streamq":
            reset = bool(old.boundary or not getattr(old, "was_greedy", True))
            abs_delta = abs(dq_float)
            with torch.no_grad():
                for name, phi in zip(self.group_names, phi_grads):
                    e = self._stream_trace[name]
                    maxv = self._stream_maxv[name]
                    e.mul_(self.stream_gamma * self.stream_lam).add_(phi)
                    maxv.mul_(self.stream_beta)
                    torch.maximum(maxv, e.abs() * abs_delta, out=maxv)
                    self.groups[name].w.addcdiv_(
                        e, maxv + self.stream_eps, value=self.stream_lr * dq_float
                    )
                    if reset:
                        e.zero_()
                    grp = self.groups[name]
                    grp.last_alpha = torch.exp(grp.beta)
                    grp.last_hot = torch.ones_like(grp.beta, dtype=torch.bool)
                    grp.last_t_snr = torch.zeros_like(grp.beta)
                    group_grads[name] = phi * dq_float
            info["stats"] = self._collect_group_stats(group_grads)
            if self.diag_enabled:
                info["diag"] = self._diag_build_update_info(
                    dq_float, dg_list, x.detach(), group_grads, old
                )
                self._diag_update_w_support(old.top_idx, group_grads.get("W"))
            self._update_target_network()
            return info
        if self.optimizer_mode == "adam":
            self.adam_optimizer.zero_grad(set_to_none=True)
            for p, gr in zip(params, grads):
                p.grad = gr
            self.adam_optimizer.step()
            for name, gr in zip(self.group_names, grads):
                g = -gr
                group_grads[name] = g
                active_mask = None
                if self.evidence_gate and name == "W":
                    active_mask = torch.zeros(self.groups["W"].shape, device=self.device, dtype=torch.bool)
                    active_mask[old.top_idx.long()] = True
                self.groups[name].diagnostics(g, active_mask=active_mask)
            info["stats"] = self._collect_group_stats(group_grads)
            if self.diag_enabled:
                info["diag"] = self._diag_build_update_info(dq_float, dg_list, x_det, group_grads, old)
                self._diag_update_w_support(old.top_idx, group_grads.get("W"))
            self._update_target_network()
            return info

        # ACORN mode
        conv_adam_pairs = []
        w_active = None
        if self.evidence_gate:
            w_active = torch.zeros(self.groups["W"].shape, device=self.device, dtype=torch.bool)
            w_active[old.top_idx.long()] = True
        for name, gr in zip(self.group_names, grads):
            g = -gr  # ACORN convention: g = sum lambda * delta * phi
            grp = self.groups[name]
            if name in self.conv_names and self.conv_adam is not None:
                group_grads[name] = g
                grp.diagnostics(g)
                conv_adam_pairs.append((grp.w, gr))
                continue
            if name in self.conv_names and self.conv_trust_region:
                gnorm = g.detach().norm()
                if gnorm > self.conv_grad_clip:
                    g = g * (self.conv_grad_clip / gnorm.clamp_min(1e-30))
            group_grads[name] = g
            if name == "W":
                phi2 = phi2_W
                ov = self._overshoot_W
            elif name == "U":
                phi2 = phi2_U
                ov = self._overshoot_U
            else:
                phi2 = None
                ov = self._conv_trust_overshoot(name, g) if self.conv_trust_region else None
            active_mask = w_active if name == "W" else None
            grp.acorn_step(g, phi2=phi2, overshoot_fn=ov,
                           active_mask=active_mask, kappa_scale=kappa_scale)
            if name in self.conv_names and self.conv_trust_region and self.conv_w_max > 0:
                grp.w.data.clamp_(-self.conv_w_max, self.conv_w_max)
        if conv_adam_pairs:
            self.conv_adam.zero_grad(set_to_none=True)
            for p, gr in conv_adam_pairs:
                p.grad = gr
            self.conv_adam.step()
        info["stats"] = self._collect_group_stats(group_grads)
        if self.diag_enabled:
            info["diag"] = self._diag_build_update_info(dq_float, dg_list, x_det, group_grads, old)
            self._diag_update_w_support(old.top_idx, group_grads.get("W"))
        self._update_target_network()
        return info

    # ------------------------------------------------------------------
    # decision step
    # ------------------------------------------------------------------

    def _current_game_name(self, frame):
        if not self.game_names:
            return 0
        if self.acorn_cycle_frames > 0:
            idx = min(frame // self.acorn_cycle_frames, len(self.game_names) - 1)
        else:
            idx = 0
        return self.game_names[idx]

    def _do_decision(self, f, inp, current_eoe):
        t = self.decision_step
        # 1) forward and choose action BEFORE any update triggered this step
        with torch.no_grad():
            s, top_idx, out = self._forward_from_inp(inp)
            if self.diag_enabled:
                self._diag_w_act_count.index_add_(
                    0, top_idx.long(), torch.ones_like(top_idx, dtype=torch.float32)
                )
                self._diag_decisions += 1
            proj_vec = self.proj[:, top_idx].sum(dim=1)
            if self.use_target_network and self.target_W is not None:
                s_target = torch.zeros(self.feat_dim, device=self.device, dtype=out.dtype)
                s_target[top_idx] = 1.0
                _, out_target = self._heads_from_s(s_target, self.target_W, self.target_U)
            else:
                out_target = out
            # one device->host transfer covers online Q/GVF, random-projection
            # values, accumulated frame-diff sum, and target-network output
            combined = torch.cat([
                out.detach(), proj_vec.detach(), self._interval_diff_sum_t.reshape(1),
                out_target.detach(),
            ]).cpu().tolist()
        out_cpu = torch.tensor(combined[:self.out_dim], dtype=torch.float32)
        out_target_cpu = torch.tensor(combined[(self.out_dim + 4):(2 * self.out_dim + 4)],
                                      dtype=torch.float32)
        q_list = combined[: self.num_actions]
        action = self._choose_action(q_list, t)
        q_max = float(max(q_list))
        q_chosen = float(q_list[action])
        q_sorted = sorted(q_list, reverse=True)
        q_margin = float(q_sorted[0] - q_sorted[1]) if len(q_sorted) > 1 else 0.0
        q_std = float(np.std(q_list))
        was_greedy = abs(q_chosen - q_max) < 1e-12
        proj_vals = combined[self.out_dim:self.out_dim + 3]
        diff_sum = float(combined[self.out_dim + 3])

        # snapshot interval values for the transition that just completed
        interval_reward = float(self._interval_reward)
        interval_eoe1 = bool(self._interval_eoe1)
        interval_eoe2 = bool(self._interval_eoe2)
        interval_eoe3 = bool(self._interval_eoe3)
        diff_count = self._interval_diff_count
        pending_switches = list(self._pending_switch_frames)
        self._pending_switch_frames = []
        train_reward = interval_reward
        if self.reward_scale:
            self._reward_trace = self.gamma * self._reward_trace + interval_reward
            self._reward_scale_count += 1
            delta_r = self._reward_trace - self._reward_scale_mean
            self._reward_scale_mean += delta_r / self._reward_scale_count
            self._reward_scale_m2 += delta_r * (self._reward_trace - self._reward_scale_mean)
            if self._reward_scale_count > 1:
                reward_var = self._reward_scale_m2 / (self._reward_scale_count - 1)
            else:
                reward_var = 1.0
            train_reward = interval_reward / math.sqrt(max(0.0, reward_var) + 1e-8)
            if interval_eoe2 or interval_eoe3:
                self._reward_trace = 0.0

        self._last_update_info = None
        if self._pending is not None:
            # finalize transition t-1 using current s_t as its next state
            diff_mean = (diff_sum / max(1, diff_count)) * self.g7_scale if diff_count else 0.0
            tr = Transition(
                inp=self._pending["inp"],
                top_idx=self._pending["top_idx"],
                action=self._pending["action"],
                reward=train_reward,
                boundary=(interval_eoe2 or interval_eoe3),
                eoe1=interval_eoe1,
                eoe2=interval_eoe2,
                eoe3=interval_eoe3,
                diff_mean=diff_mean,
                proj_targets=tuple(float(x) for x in proj_vals),
                was_greedy=self._pending.get("was_greedy", True),
            )
            self.buffer.append(tr)

            # reset interval accumulator for the next transition
            self._interval_reward = 0.0
            self._interval_eoe1 = False
            self._interval_eoe2 = False
            self._interval_eoe3 = False
            self._interval_diff_sum_t = torch.zeros((), device=self.device, dtype=torch.float32)
            self._interval_diff_count = 0

            # snapshot "cold" synapses before any post-switch update
            for sw_frame in pending_switches:
                tracker = {"trigger_frame": int(sw_frame), "end_frame": int(sw_frame) + 5000, "cold": {}, "ever": {}}
                for name in self.group_names:
                    grp = self.groups[name]
                    if grp.last_hot is not None:
                        cold = ~grp.last_hot
                    elif grp.last_t_snr is not None:
                        cold = grp.last_t_snr < self.kappa
                    else:
                        cold = torch.ones(grp.shape, device=self.device, dtype=torch.bool)
                    tracker["cold"][name] = cold
                    tracker["ever"][name] = torch.zeros_like(cold)
                self._reopen_trackers.append(tracker)

            if len(self.buffer) >= self.n_step:
                oldest = self.buffer[0]
                info = self._update_transition(oldest, list(self.buffer), out_target_cpu,
                                               current_inp=inp)
                self._last_update_info = info
                self.buffer.pop(0)

            # accumulate post-switch hot masks and finalize trackers
            active = []
            for tracker in self._reopen_trackers:
                for name in self.group_names:
                    grp = self.groups[name]
                    if grp.last_hot is not None:
                        tracker["ever"][name] |= grp.last_hot
                if f >= tracker["end_frame"]:
                    self._write_reopen_event(tracker, f)
                else:
                    active.append(tracker)
            self._reopen_trackers = active

        # pending state for transition t
        self._pending = {
            "inp": inp.detach().clone(),
            "top_idx": top_idx.detach(),
            "action": int(action),
            "was_greedy": was_greedy,
        }

        # logging row (raw reward; training may use scaled reward)
        self._log_decision(f, t, action, q_max, q_chosen, interval_reward,
                           interval_eoe1, interval_eoe2, interval_eoe3, current_eoe,
                           q_margin, q_std)
        self._maybe_log_fps(f)
        self._maybe_snapshot(f)

        self.last_action = int(action)
        self.decision_step += 1
        return int(action)

    # ------------------------------------------------------------------
    # frame()
    # ------------------------------------------------------------------

    def frame(self, observation_rgb8, reward, end_of_episode, *, eval_mode=False, **kwargs):
        f = self._frame_idx
        inp, diff_mean = self._preprocess(observation_rgb8)

        if eval_mode:
            if f % self.action_repeat == 0:
                with torch.no_grad():
                    _, _, out = self._forward_from_inp(inp)
                    q = out[: self.num_actions].detach().cpu().tolist()
                    self.last_action = self._choose_action(q)
            self._frame_idx = f + 1
            return int(self.last_action)

        # accumulate the 4-frame interval that just advanced
        if f > 0:
            self._interval_reward += float(reward)
            if end_of_episode == 1:
                self._interval_eoe1 = True
            elif end_of_episode == 2:
                self._interval_eoe2 = True
            elif end_of_episode == 3:
                self._interval_eoe3 = True
            self._interval_diff_sum_t = self._interval_diff_sum_t + diff_mean
            self._interval_diff_count += 1
        if end_of_episode == 3:
            self._pending_switch_frames.append(f)

        if f % self.action_repeat == 0:
            action = self._do_decision(f, inp, end_of_episode)
        else:
            action = self.last_action
        self._frame_idx = f + 1
        return int(action)

    # ------------------------------------------------------------------
    # logging
    # ------------------------------------------------------------------

    def _init_logs(self):
        os.makedirs(self.directory, exist_ok=True)
        self._log_path = os.path.join(self.directory, "log.csv")
        self._log_file = open(self._log_path, "w", newline="")
        self._log_writer = csv.writer(self._log_file)
        header = [
            "frame", "decision_step", "game_id", "action", "reward", "end_of_episode",
            "q_max", "q_chosen", "target", "delta_q", "loss", "updated",
        ]
        header += [f"gvf_err_{i}" for i in range(12)]
        for g in self.group_names:
            header += [
                f"{g}_mean_abs_g", f"{g}_mean_t_snr", f"{g}_frac_hot",
                f"{g}_mean_alpha", f"{g}_median_alpha", f"{g}_p10_alpha",
                f"{g}_p90_alpha", f"{g}_mean_abs_w",
            ]
        self._log_header = header
        self._log_writer.writerow(header)

        self._reopen_file = open(os.path.join(self.directory, "reopen_events.csv"), "w", newline="")
        self._reopen_writer = csv.writer(self._reopen_file)
        self._reopen_writer.writerow([
            "trigger_frame", "finalize_frame", "group", "cold_count",
            "reopened_count", "fraction_reopened",
        ])

        self._hist_file = open(os.path.join(self.directory, "w_histograms.csv"), "w", newline="")
        self._hist_writer = csv.writer(self._hist_file)
        self._hist_writer.writerow(["frame", "quantile", "t_snr", "alpha"])

        self._fps_file = open(os.path.join(self.directory, "fps.csv"), "w", newline="")
        self._fps_writer = csv.writer(self._fps_file)
        self._fps_writer.writerow(["frame", "fps", "wall_elapsed_s"])

        if self.diag_enabled:
            self._diag_file = open(os.path.join(self.directory, "diagnostics.csv"), "w", newline="")
            self._diag_writer = csv.writer(self._diag_file)
            header = [
                "frame", "decision_step", "game_id", "action", "epsilon", "reward",
                "q_max", "q_chosen", "q_margin", "q_std", "target", "delta_q", "loss",
                "q_loss", "gvf_loss_sum",
            ]
            header += [f"gvf_loss_{i}" for i in range(12)]
            header += [
                "q_grad_norm_W", "gvf_grad_norm_W", "q_grad_norm_U", "gvf_grad_norm_U",
            ]
            header += [f"{g}_grad_norm" for g in self.group_names]
            header += [
                "W_active_t_snr_mean", "W_active_t_snr_p90", "W_active_frac_ge_kappa",
            ]
            for g in self.group_names:
                header += [
                    f"{g}_mean_abs_h", f"{g}_max_abs_h", f"{g}_mean_beta",
                    f"{g}_beta_std", f"{g}_frac_beta_changed",
                ]
            self._diag_writer.writerow(header)

            self._diag_w_file = open(os.path.join(self.directory, "diagnostics_w_rows.csv"), "w", newline="")
            self._diag_w_writer = csv.writer(self._diag_w_file)
            self._diag_w_writer.writerow([
                "frame", "decision_step", "row", "p_i",
                "t_snr_q50", "t_snr_q90", "t_snr_max",
                "active_t_snr_q50", "active_t_snr_q90", "active_t_snr_max",
                "active_t_snr_mean", "beta_mean", "alpha_mean", "w_abs_mean",
            ])
            self._diag_w_file.flush()
            self._diag_file.flush()

    def _write_notes(self):
        try:
            import json
            notes = {
                "optimizer": self.optimizer_mode,
                "conv_optimizer": self.conv_optimizer if self.use_conv else "none",
                "conv_stem_present": self.use_conv,
                "conv_overshoot_bound": "skipped (phi_eff not formed for conv stem)",
                "conv_phi_eff_for_eligibility": "unit (phi2=1)",
                "conv_notes": "conv stem gradient flows through straight-through k-WTA; overshoot bound skipped",
                "conv_trust_region": self.conv_trust_region,
                "conv_trust_eta": self.conv_trust_eta,
                "conv_w_max": self.conv_w_max,
                "conv_grad_clip": self.conv_grad_clip,
                "normalize_obs": self.normalize_obs,
                "reward_scale": self.reward_scale,
                "layer_norm": self.layer_norm,
                "sparse_init": self.sparse_init,
                "stream_lr": self.stream_lr,
                "stream_lam": self.stream_lam,
                "stream_beta": self.stream_beta,
                "stream_gamma": self.stream_gamma,
                "stream_eps": self.stream_eps,
                "reward_clip": self.reward_clip,
                "huber_delta": self.huber_delta,
                "target_network": self.use_target_network,
                "target_sync_decisions": self.target_sync_decisions,
                "target_polyak": self.target_polyak,
                "k": self.k,
                "conv_channels": self.conv_channels,
                "hidden_width": self.hidden_width,
                "num_gvf": self.num_gvf,
                "evidence_gate": self.evidence_gate,
                "evidence_prior_var": self.evidence_prior_var,
                "evidence_sample_prior": self.evidence_sample_prior,
                "use_spr": self.use_spr,
                "spr_dim": self.spr_dim,
                "spr_scale": self.spr_scale,
                "spr_lr": self.spr_lr,
                "spr_tau": self.spr_tau,
                "surprise_reopen": self.surprise_reopen,
                "surprise_window_decisions": self.surprise_window_decisions,
                "surprise_kappa_scale": self.surprise_kappa_scale,
                "n_step": self.n_step,
                "action_repeat": self.action_repeat,
                "gamma": self.gamma,
                "eta_theta": self.eta_theta,
                "lam": self.lam,
                "kappa": self.kappa,
                "eta_overshoot": self.eta_overshoot,
                "zeta": self.zeta,
                "alpha0": self.alpha0,
                "use_gate": self.use_gate,
                "meta": self.meta,
                "diagnostics_enabled": self.diag_enabled,
                "device": str(self.device),
                "torch": torch.__version__,
            }
            with open(os.path.join(self.directory, "agent_notes.json"), "w") as fh:
                json.dump(notes, fh, indent=2)
        except Exception:
            pass

    def _log_decision(self, f, t, action, q_max, q_chosen, reward,
                      eoe1, eoe2, eoe3, current_eoe, q_margin, q_std):
        if not self.log_enabled:
            return
        info = self._last_update_info
        if info is None:
            target = float("nan")
            delta_q = float("nan")
            loss = float("nan")
            gvf_errors = [float("nan")] * 12
            updated = 0
            stats = self._collect_group_stats({name: None for name in self.group_names})
        else:
            target = float(info["target"])
            delta_q = float(info["delta_q"])
            loss = float(info["loss"])
            gvf_errors = info["gvf_errors"]
            gvf_errors = (list(gvf_errors) + [0.0] * 12)[:12]
            updated = 1
            stats = info["stats"]

        if eoe3:
            eoe_log = 3
        elif eoe2:
            eoe_log = 2
        elif eoe1:
            eoe_log = 1
        else:
            eoe_log = int(current_eoe)

        row = [
            f, t, self._current_game_name(f), int(action), float(reward), eoe_log,
            q_max, q_chosen, target, delta_q, loss, updated,
        ]
        row += gvf_errors
        for name in self.group_names:
            st = stats[name]
            row += [
                st["mean_abs_g"], st["mean_t_snr"], st["frac_hot"],
                st["mean_alpha"], st["median_alpha"], st["p10_alpha"],
                st["p90_alpha"], st["mean_abs_w"],
            ]
        self._log_writer.writerow(row)
        self._log_rows_since_flush += 1
        if self._log_rows_since_flush >= 100:
            self._log_file.flush()
            self._log_rows_since_flush = 0
        self._log_diag_row(f, t, action, q_max, q_chosen, reward, q_margin, q_std)

    @torch.no_grad()
    def _diag_group_state(self):
        parts = []
        for name in self.group_names:
            grp = self.groups[name]
            h = grp.h.detach()
            beta = grp.beta.detach()
            h_abs = h.abs()
            parts.append(torch.stack([
                h_abs.mean(),
                h_abs.max(),
                beta.mean(),
                beta.std(unbiased=False),
                ((beta - grp.beta0).abs() > 1e-6).float().mean(),
            ]))
        vals = torch.stack(parts).detach().cpu().tolist()
        out = {}
        for name, v in zip(self.group_names, vals):
            out[name] = v
        return out

    def _log_diag_row(self, f, t, action, q_max, q_chosen, reward, q_margin, q_std):
        if not self.diag_enabled or self._diag_writer is None:
            return
        info = self._last_update_info
        diag = info.get("diag") if isinstance(info, dict) else None
        eps = self._current_epsilon()
        if diag is None:
            target = float("nan")
            dq = float("nan")
            loss = float("nan")
            q_loss = float("nan")
            gvf_losses = [float("nan")] * 12
            qW = gvfW = qU = gvfU = float("nan")
            grad_norms = {n: float("nan") for n in self.group_names}
        else:
            target = float(info["target"])
            dq = float(info["delta_q"])
            loss = float(info["loss"])
            q_loss = float(diag["q_loss"])
            gvf_losses = (list(diag["gvf_losses"]) + [0.0] * 12)[:12]
            qW = diag["q_grad_norm_W"]
            gvfW = diag["gvf_grad_norm_W"]
            qU = diag["q_grad_norm_U"]
            gvfU = diag["gvf_grad_norm_U"]
            grad_norms = diag["grad_norms"]

        if self._diag_active_stats is not None:
            a_mean, a_p90, a_frac = self._diag_active_stats
        else:
            a_mean = a_p90 = a_frac = float("nan")

        row = [
            f, t, self._current_game_name(f), int(action), eps, float(reward),
            q_max, q_chosen, q_margin, q_std, target, dq, loss, q_loss,
            sum(gvf_losses) if diag else float("nan"),
        ]
        row += gvf_losses
        row += [qW, gvfW, qU, gvfU]
        row += [grad_norms.get(n, float("nan")) for n in self.group_names]
        row += [a_mean, a_p90, a_frac]
        gstate = self._diag_group_state()
        for name in self.group_names:
            row += gstate[name]
        self._diag_writer.writerow(row)
        if t % 100 == 0:
            self._diag_file.flush()

    def _maybe_diag_w_snapshot(self, f):
        if not self.diag_enabled or self._diag_w_writer is None:
            return
        if f < self._diag_next_w_frame:
            return
        grp = self.groups["W"]
        t_full = grp.last_t_snr
        if t_full is None:
            t_full = torch.zeros_like(grp.beta)
        alpha = grp.last_alpha if grp.last_alpha is not None else torch.exp(grp.beta)
        t_full = t_full.detach().cpu().numpy()
        alpha_np = alpha.detach().cpu().numpy()
        beta_np = grp.beta.detach().cpu().numpy()
        w_np = grp.w.detach().cpu().numpy()
        mu_np = self._diag_w_mu.detach().cpu().numpy()
        sq_np = self._diag_w_sq.detach().cpu().numpy()
        active_t = np.abs(mu_np) / np.sqrt(np.clip(sq_np - mu_np * mu_np, 1e-16, None))
        counts = self._diag_w_act_count.detach().cpu().numpy()
        p_i = counts / max(1, self._diag_decisions)
        qs = np.quantile(t_full, [0.5, 0.9, 1.0], axis=1).T
        qa = np.quantile(active_t, [0.5, 0.9, 1.0], axis=1).T
        a_mean = active_t.mean(axis=1)
        b_mean = beta_np.mean(axis=1)
        a_alpha = alpha_np.mean(axis=1)
        w_mean = np.abs(w_np).mean(axis=1)
        for row_i in range(t_full.shape[0]):
            self._diag_w_writer.writerow([
                f, self.decision_step, row_i, float(p_i[row_i]),
                float(qs[row_i, 0]), float(qs[row_i, 1]), float(qs[row_i, 2]),
                float(qa[row_i, 0]), float(qa[row_i, 1]), float(qa[row_i, 2]),
                float(a_mean[row_i]), float(b_mean[row_i]), float(a_alpha[row_i]),
                float(w_mean[row_i]),
            ])
        self._diag_w_file.flush()
        self._diag_next_w_frame += 5000

    def _write_reopen_event(self, tracker, finalize_frame):
        trigger = tracker["trigger_frame"]
        # per group
        total_cold = 0
        total_reopened = 0
        rows = []
        for name in self.group_names:
            cold = tracker["cold"][name]
            ever = tracker["ever"][name]
            c = int(cold.sum().item())
            r = int((cold & ever).sum().item())
            total_cold += c
            total_reopened += r
            frac = (r / c) if c > 0 else float("nan")
            rows.append([trigger, finalize_frame, name, c, r, frac])
        frac_all = (total_reopened / total_cold) if total_cold > 0 else float("nan")
        rows.append([trigger, finalize_frame, "ALL", total_cold, total_reopened, frac_all])
        if self.log_enabled:
            for row in rows:
                self._reopen_writer.writerow(row)
            self._reopen_file.flush()
        print(f"REOPEN trigger={trigger} finalize={finalize_frame} ALL {total_reopened}/{total_cold} = {frac_all:.4f}")

    def _maybe_snapshot(self, f):
        self._maybe_diag_w_snapshot(f)
        if not self.log_enabled:
            return
        if f < self._next_snapshot_frame:
            return
        tq, aq = self.groups["W"].quantiles(100)
        for i in range(100):
            self._hist_writer.writerow([f, i, tq[i], aq[i]])
        self._hist_file.flush()
        while self._next_snapshot_frame <= f:
            self._next_snapshot_frame += 500

    def _maybe_log_fps(self, f):
        frames = f - self._fps_last_frame
        if frames < 10000:
            return
        now = time.time()
        elapsed = max(1e-9, now - self._fps_last_time)
        fps = frames / elapsed
        print(f"FPS frame={f} fps={fps:.1f}")
        if self.log_enabled:
            self._fps_writer.writerow([f, fps, now - self._start_time])
            self._fps_file.flush()
        self._fps_last_time = now
        self._fps_last_frame = f

    def save_model(self, filename: str) -> None:
        if self.log_enabled and self._log_file is not None:
            try:
                self._log_file.flush()
                self._log_file.close()
            except Exception:
                pass
            for fh in (self._reopen_file, self._hist_file, self._fps_file):
                if fh is not None:
                    try:
                        fh.flush()
                        fh.close()
                    except Exception:
                        pass
            self._log_file = None
        elapsed = max(1e-9, time.time() - self._start_time)
        if self._frame_idx > 0:
            print(f"FINAL_FPS frames={self._frame_idx} elapsed={elapsed:.2f}s fps={self._frame_idx / elapsed:.1f}")
        try:
            state = {name: {"w": grp.w.detach().cpu(), "beta": grp.beta.detach().cpu()}
                     for name, grp in self.groups.items()}
            torch.save(state, filename)
        except Exception:
            pass
