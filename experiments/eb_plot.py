#!/usr/bin/env python3
"""E-B: learnable support (fraction of synapses with t_snr >= kappa) over time."""

import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment-dir", default=None)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    args = p.parse_args()
    exp_dirs = args.experiment_dir
    if exp_dirs is None:
        exp_dirs = sorted(glob.glob(os.path.join(ROOT, "atari_benchmark", "atari_results", "eb_*")))
    if isinstance(exp_dirs, str):
        exp_dirs = [exp_dirs]
    logs = []
    for d in exp_dirs:
        logs += sorted(glob.glob(os.path.join(d, "*", "log.csv")))
    if not logs:
        raise SystemExit("no E-B logs found")

    groups = ["W", "U"]
    series = {}
    for pth in logs:
        with open(pth, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    f = int(row["frame"])
                except (ValueError, KeyError):
                    continue
                for g in groups:
                    try:
                        v = float(row[f"{g}_frac_hot"])
                    except (ValueError, KeyError):
                        continue
                    series.setdefault(g, {}).setdefault(f, []).append(v)
    os.makedirs(args.out_dir, exist_ok=True)
    summary = os.path.join(args.out_dir, "eb_summary.csv")
    with open(summary, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame"] + [f"{g}_frac_hot" for g in groups])
        frames = sorted(series.get("W", {}).keys())
        for f in frames:
            row = [f] + [float(np.mean(series[g][f])) for g in groups]
            w.writerow(row)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for g in groups:
        frames = sorted(series.get(g, {}).keys())
        vals = [float(np.mean(series[g][f])) for f in frames]
        ax.plot(np.array(frames) / 1000.0, vals, label=g)
    ax.set_xlabel("frame (thousands)")
    ax.set_ylabel("fraction hot (t_snr >= kappa)")
    ax.set_title("E-B: learnable support over time")
    ax.legend()
    fig.tight_layout()
    plot = os.path.join(args.out_dir, "eb_plot.png")
    fig.savefig(plot, dpi=150)
    print(f"wrote {plot} and {summary}")


if __name__ == "__main__":
    main()
