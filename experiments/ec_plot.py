#!/usr/bin/env python3
"""E-C: ACORN vs Adam reward-per-minute learning curve, 3 seeds, mean +/- range."""

import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_curve(path, checkpoints):
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                rows.append((int(row["frame"]), float(row["reward"])))
            except (ValueError, KeyError):
                continue
    rows.sort()
    frames = np.array([f for f, _ in rows], dtype=float)
    rewards = np.array([r for _, r in rows], dtype=float)
    out = []
    for cp in checkpoints:
        mask = frames <= cp
        total = float(rewards[mask].sum()) if mask.any() else 0.0
        # reward per minute at 60 Hz: 3600 frames per minute
        out.append(3600.0 * total / max(1.0, float(cp)))
    return np.array(out)


def load_experiment(root, exp_name):
    paths = sorted(glob.glob(os.path.join(root, exp_name, "*", "log.csv")))
    if not paths:
        return None
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(ROOT, "atari_benchmark", "atari_results"))
    p.add_argument("--game", default="asterix")
    p.add_argument("--config-stem", default="ec")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    args = p.parse_args()

    acorn_paths = load_experiment(args.root, f"{args.config_stem}_acorn_{args.game}")
    adam_paths = load_experiment(args.root, f"{args.config_stem}_adam_{args.game}")
    if not acorn_paths or not adam_paths:
        raise SystemExit(f"missing logs: acorn={acorn_paths} adam={adam_paths}")

    max_f = 0
    for paths in (acorn_paths, adam_paths):
        for pth in paths:
            with open(pth) as fh:
                r = csv.reader(fh)
                next(r, None)
                for row in r:
                    try:
                        max_f = max(max_f, int(row[0]))
                    except (ValueError, IndexError):
                        pass
    checkpoints = list(range(5000, max_f + 1, 5000))
    if not checkpoints:
        checkpoints = [max_f]

    def aggregate(paths):
        curves = [read_curve(pth, checkpoints) for pth in paths]
        arr = np.vstack(curves)
        return arr.mean(axis=0), arr.min(axis=0), arr.max(axis=0), len(curves)

    ac_m, ac_lo, ac_hi, n_ac = aggregate(acorn_paths)
    ad_m, ad_lo, ad_hi, n_ad = aggregate(adam_paths)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "ec_curve.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "acorn_mean", "acorn_min", "acorn_max", "adam_mean", "adam_min", "adam_max"])
        for i, cp in enumerate(checkpoints):
            w.writerow([cp, ac_m[i], ac_lo[i], ac_hi[i], ad_m[i], ad_lo[i], ad_hi[i]])

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.array(checkpoints) / 1000.0
    ax.plot(x, ac_m, label=f"ACORN (n={n_ac})")
    ax.fill_between(x, ac_lo, ac_hi, alpha=0.2)
    ax.plot(x, ad_m, label=f"Adam (n={n_ad})")
    ax.fill_between(x, ad_lo, ad_hi, alpha=0.2)
    ax.set_xlabel("frame (thousands)")
    ax.set_ylabel("reward per minute (cumulative, 60 Hz)")
    ax.set_title(f"E-C: ACORN vs Adam on {args.game}")
    ax.legend()
    fig.tight_layout()
    plot_path = os.path.join(args.out_dir, "ec_curve.png")
    fig.savefig(plot_path, dpi=150)

    print(f"final ACORN reward/min = {ac_m[-1]:.2f} (range {ac_lo[-1]:.2f}..{ac_hi[-1]:.2f}, n={n_ac})")
    print(f"final Adam  reward/min = {ad_m[-1]:.2f} (range {ad_lo[-1]:.2f}..{ad_hi[-1]:.2f}, n={n_ad})")
    print(f"wrote {plot_path} and {csv_path}")


if __name__ == "__main__":
    main()
