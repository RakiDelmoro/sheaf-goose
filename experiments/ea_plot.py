#!/usr/bin/env python3
"""E-A: reopening test plot + summary CSV.

Reads <experiment_dir>/<seed>/log.csv and reopen_events.csv produced by the
harness runs.  Produces one plot (mean t_snr and mean alpha vs time with switch
markers) and one summary CSV (log-spaced bins around each switch).
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_seed_logs(experiment_dirs):
    logs = []
    for d in experiment_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*", "log.csv"))):
            logs.append(p)
    return logs


def read_log(path):
    rows = []
    with open(path, newline="") as fh:
        r = csv.DictReader(fh)
        for row in r:
            try:
                wt = float(row["W_mean_t_snr"]); wa = float(row["W_mean_alpha"]); wh = float(row["W_frac_hot"])
                ut = float(row["U_mean_t_snr"]); ua = float(row["U_mean_alpha"]); uh = float(row["U_frac_hot"])
                rows.append({
                    "frame": int(row["frame"]),
                    "game_id": row["game_id"],
                    "action": int(row["action"]),
                    "reward": float(row["reward"]),
                    "W_t": wt, "W_a": wa, "W_hot": wh,
                    "U_t": ut, "U_a": ua, "U_hot": uh,
                    "ALL_t": 0.5 * (wt + ut),
                    "ALL_a": 0.5 * (wa + ua),
                    "ALL_hot": 0.5 * (wh + uh),
                })
            except (ValueError, KeyError):
                continue
    return rows


def group_columns(row, prefix):
    vals = {}
    for name in ("W", "U"):
        vals[name] = (row[f"{name}_t"], row[f"{name}_a"], row[f"{name}_hot"])
    return vals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment-dir", nargs="+", default=None)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    args = p.parse_args()

    exp_dirs = args.experiment_dir
    if exp_dirs is None:
        root = os.path.join(ROOT, "atari_benchmark", "atari_results")
        exp_dirs = sorted(glob.glob(os.path.join(root, "ea_*")))
    if not exp_dirs:
        raise SystemExit("no E-A experiment directories found")

    logs = find_seed_logs(exp_dirs)
    if not logs:
        raise SystemExit(f"no log.csv files under {exp_dirs}")
    runs = [read_log(p) for p in logs]
    runs = [r for r in runs if r]
    if not runs:
        raise SystemExit("empty logs")

    # derive switch frames from game_id changes
    switch_frames = []
    last_game = None
    for row in runs[0]:
        if last_game is not None and row["game_id"] != last_game:
            switch_frames.append(row["frame"])
        last_game = row["game_id"]
    if not switch_frames:
        # fallback: known E-A markers (40k, 80k) if present in the data
        max_f = max(r[-1]["frame"] for r in runs)
        if max_f >= 80000:
            switch_frames = [40000, 80000]

    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "ea_summary.csv")
    plot_path = os.path.join(args.out_dir, "ea_plot.png")

    # --- log-spaced bins around each switch ---
    dt_edges = [-5000, -2500, -1000, -500, -250, -100, -50, -20, -10, -5, -2, -1,
                1, 2, 5, 10, 20, 50, 100, 250, 500, 1000, 2500, 5000]
    summary_rows = []
    for si, sw in enumerate(switch_frames):
        for lo, hi in zip(dt_edges[:-1], dt_edges[1:]):
            values = {"ALL_t": [], "ALL_a": [], "ALL_hot": [], "W_t": [], "W_a": [],
                      "U_t": [], "U_a": [], "W_hot": [], "U_hot": []}
            for run in runs:
                selected = [r for r in run if sw + lo <= r["frame"] < sw + hi]
                if not selected:
                    continue
                vals = {
                    "W_t": np.mean([r["W_t"] for r in selected]),
                    "W_a": np.mean([r["W_a"] for r in selected]),
                    "W_hot": np.mean([r["W_hot"] for r in selected]),
                    "U_t": np.mean([r["U_t"] for r in selected]),
                    "U_a": np.mean([r["U_a"] for r in selected]),
                    "U_hot": np.mean([r["U_hot"] for r in selected]),
                }
                vals["ALL_t"] = 0.5 * (vals["W_t"] + vals["U_t"])
                vals["ALL_a"] = 0.5 * (vals["W_a"] + vals["U_a"])
                vals["ALL_hot"] = 0.5 * (vals["W_hot"] + vals["U_hot"])
                for k, v in vals.items():
                    values[k].append(v)
            row = {
                "switch_index": si, "switch_frame": sw, "dt_lo": lo, "dt_hi": hi,
            }
            for k, arr in values.items():
                row[k] = float(np.mean(arr)) if arr else float("nan")
            summary_rows.append(row)

    with open(summary_path, "w", newline="") as fh:
        header = ["switch_index", "switch_frame", "dt_lo", "dt_hi",
                  "ALL_t", "ALL_a", "ALL_hot", "W_t", "W_a", "W_hot", "U_t", "U_a", "U_hot"]
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    # --- time series plot (500-frame bins, mean across seeds) ---
    def binned(series_key_t, series_key_a):
        # align by frame bins across runs
        max_f = max(r[-1]["frame"] for r in runs)
        edges = np.arange(0, max_f + 500, 500)
        t_curves, a_curves = [], []
        for run in runs:
            frames = np.array([r["frame"] for r in run])
            tv = np.array([r[series_key_t] for r in run])
            av = np.array([r[series_key_a] for r in run])
            idx = np.clip(np.digitize(frames, edges) - 1, 0, len(edges) - 2)
            t_bin = np.full(len(edges) - 1, np.nan)
            a_bin = np.full(len(edges) - 1, np.nan)
            for b in range(len(edges) - 1):
                m = idx == b
                if m.any():
                    t_bin[b] = tv[m].mean()
                    a_bin[b] = av[m].mean()
            t_curves.append(t_bin)
            a_curves.append(a_bin)
        return edges[:-1] + 250, np.nanmean(t_curves, axis=0), np.nanmean(a_curves, axis=0)

    x, all_t, all_a = binned("ALL_t", "ALL_a")
    _, w_t, w_a = binned("W_t", "W_a")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(x / 1000.0, all_t, label="ALL mean t_snr", lw=1.5)
    axes[0].plot(x / 1000.0, w_t, label="W mean t_snr", lw=1.0, alpha=0.7)
    axes[0].set_ylabel("mean t_snr")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title("E-A: ACORN reopening at game switches")
    axes[1].plot(x / 1000.0, all_a, label="ALL mean alpha", lw=1.5)
    axes[1].plot(x / 1000.0, w_a, label="W mean alpha", lw=1.0, alpha=0.7)
    axes[1].set_ylabel("mean alpha")
    axes[1].set_xlabel("frame (thousands)")
    axes[1].legend(loc="upper right", fontsize=8)
    for ax in axes:
        for sw in switch_frames:
            ax.axvline(sw / 1000.0, color="k", ls="--", alpha=0.7)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)

    # --- headline reopen numbers ---
    reopen = []
    for p in glob.glob(os.path.join(exp_dirs[0], "*", "reopen_events.csv")):
        with open(p, newline="") as fh:
            for row in csv.DictReader(fh):
                if row["group"] == "ALL":
                    reopen.append(row)
    headline = []
    for row in reopen:
        try:
            headline.append({
                "trigger_frame": int(row["trigger_frame"]),
                "finalize_frame": int(row["finalize_frame"]),
                "cold_count": int(row["cold_count"]),
                "reopened_count": int(row["reopened_count"]),
                "fraction_reopened": float(row["fraction_reopened"]),
            })
        except (ValueError, KeyError):
            pass
    if headline:
        fracs = [h["fraction_reopened"] for h in headline]
        print("HEADLINE fraction of previously-cold synapses that become hot within 5000 frames:")
        for h in headline:
            print("  trigger=%d finalize=%d reopened=%d/%d frac=%.4f" % (
                h["trigger_frame"], h["finalize_frame"], h["reopened_count"],
                h["cold_count"], h["fraction_reopened"]))
        print("HEADLINE_MEAN_ALL_TRIGGERS=%.4f" % float(np.mean(fracs)))
        with open(os.path.join(args.out_dir, "ea_headline.json"), "w") as fh:
            json.dump(headline, fh, indent=2)
    else:
        print("No reopen_events.csv found")
    print(f"wrote {plot_path} and {summary_path}")


if __name__ == "__main__":
    main()
