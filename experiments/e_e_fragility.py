#!/usr/bin/env python3
"""E-E: theta fragility on Sutton's weight-flipping problem (not on Atari).

Correct weight-flipping problem as in Degris et al. (2024):
- 20 inputs x_t ~ N(0, I)
- target weights: first 15 are 0 (constant), last 5 are +/-1 and one of the
  five is flipped every 20 samples with probability 0.5
- target y = w* . x; loss = (x^T w - y)^2
- a 10x change in target scale is tested (target weights +/-1 vs +/-10).

The ACORN/Autostep normaliser is theta = eta_theta / sqrt(sq).  We sweep
eta_theta and report the ratio of best eta_theta between the two scales.
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from agent import ACORNGroup  # noqa: E402


def run_flip(scale, eta_theta, steps=2500, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = 20
    grp = ACORNGroup("flip", (d,), torch.device("cpu"), alpha0=1e-3,
                     eta_theta=eta_theta, lam=1e-2, kappa=1.0, zeta=0.0,
                     use_gate=False, meta=True, alpha_min=1e-7, alpha_max=1.0)
    with torch.no_grad():
        grp.w.zero_()
    w_true = np.zeros(d, dtype=np.float64)
    w_true[15:] = rng.choice([-1.0, 1.0], size=5) * scale
    losses = []
    for t in range(steps):
        if t > 0 and t % 20 == 0:
            idx = 15 + int(rng.integers(5))
            if rng.random() < 0.5:
                w_true[idx] = -w_true[idx]
        x_np = rng.normal(size=d)
        x = torch.tensor(x_np, dtype=torch.float32)
        y = float(np.dot(w_true, x_np))
        pred = float((grp.w.detach() * x).sum().item())
        delta = y - pred
        g = delta * x
        grp.acorn_step(g, phi2=x * x)
        if t >= steps // 2:
            losses.append((y - pred) ** 2)
    return float(np.mean(losses))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    p.add_argument("--steps", type=int, default=2500)
    args = p.parse_args()

    etas = np.logspace(-5, 1, 19)  # 3 values per decade
    scales = [1.0, 10.0]
    results = []
    for scale in scales:
        for eta in etas:
            mse = run_flip(scale, float(eta), steps=args.steps)
            results.append({"target_scale": scale, "eta_theta": float(eta), "eval_mse": mse})
            print(f"scale={scale:4.1f} eta_theta={eta:9.3e} eval_mse={mse:.4g}")

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "ee_fragility.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["target_scale", "eta_theta", "eval_mse"])
        w.writeheader()
        w.writerows(results)

    best = {}
    for scale in scales:
        finite = [r for r in results if r["target_scale"] == scale and np.isfinite(r["eval_mse"])]
        best[scale] = min(finite, key=lambda r: r["eval_mse"])["eta_theta"]
    ratio = max(best.values()) / min(best.values())
    print(f"best eta_theta scale=1: {best[1.0]:.3e}  scale=10: {best[10.0]:.3e}  ratio={ratio:.2f}")
    print(f"wrote {csv_path}")
    return ratio


if __name__ == "__main__":
    main()
