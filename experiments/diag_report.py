#!/usr/bin/env python3
"""Summarize Step 0 diagnostics into a markdown report."""

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def finite(vals):
    a = np.asarray(vals, dtype=np.float64)
    return a[np.isfinite(a)]


def col(rows, key):
    return finite([r.get(key, "nan") for r in rows])


def stats_line(name, arr):
    if arr.size == 0:
        return f"| {name} | n/a | n/a | n/a |"
    return (f"| {name} | {np.median(arr):.4g} | {np.mean(arr):.4g} | "
            f"{np.percentile(arr, 99):.4g} |")


def summarize_run(label, directory, out):
    diag = load_csv(os.path.join(directory, "diagnostics.csv"))
    log = load_csv(os.path.join(directory, "log.csv"))
    wrows = load_csv(os.path.join(directory, "diagnostics_w_rows.csv"))
    notes_path = os.path.join(directory, "agent_notes.json")

    out.append(f"## {label}\n")
    out.append(f"Directory: `{os.path.relpath(directory, ROOT)}`\n")
    out.append("### Q values, targets and losses\n")
    out.append("| metric | median | mean | p99 |")
    out.append("|---|---:|---:|---:|")
    for key in ("q_max", "target", "q_chosen", "delta_q", "q_loss", "gvf_loss_sum"):
        out.append(stats_line(key, col(diag, key)))
    out.append("")

    out.append("### Per-GVF-head loss (median / mean / p99)\n")
    out.append("| head | median | mean | p99 |")
    out.append("|---|---:|---:|---:|")
    for i in range(12):
        out.append(stats_line(f"G{i}", col(diag, f"gvf_loss_{i}")))
    out.append("")

    out.append("### Q vs GVF gradient norms\n")
    out.append("| group/norm | median | mean | p99 |")
    out.append("|---|---:|---:|---:|")
    for key in ("q_grad_norm_W", "gvf_grad_norm_W", "q_grad_norm_U",
                "gvf_grad_norm_U", "W_grad_norm", "U_grad_norm",
                "conv1_grad_norm", "conv2_grad_norm", "conv3_grad_norm"):
        out.append(stats_line(key, col(diag, key)))
    out.append("")

    out.append("### ACORN state drift\n")
    out.append("| metric | median | mean | p99 |")
    out.append("|---|---:|---:|---:|")
    for key in ("W_mean_abs_h", "W_max_abs_h", "U_mean_abs_h", "U_max_abs_h",
                "U_mean_beta", "U_beta_std", "U_frac_beta_changed",
                "W_active_t_snr_mean", "W_active_t_snr_p90",
                "W_active_frac_ge_kappa"):
        out.append(stats_line(key, col(diag, key)))
    out.append("")

    out.append("### Group hot fractions and weights (log.csv)\n")
    out.append("| group | hot first | hot last | hot max | alpha first | alpha last | mean|w| first | mean|w| last |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for g in ("conv1", "conv2", "conv3", "W", "U"):
        if not log or f"{g}_frac_hot" not in log[0]:
            continue
        hot = col(log, f"{g}_frac_hot")
        alpha = col(log, f"{g}_mean_alpha")
        w = col(log, f"{g}_mean_abs_w")
        out.append(f"| {g} | {hot[0]:.4g} | {hot[-1]:.4g} | {hot.max():.4g} | "
                   f"{alpha[0]:.6g} | {alpha[-1]:.6g} | {w[0]:.6g} | {w[-1]:.6g} |")
    out.append("")

    out.append("### Reward per 10k-frame block\n")
    out.append("| frames | epsilon_end | reward/min | q_max median | loss median | W_hot | U_hot |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for start in range(0, len(log), 2500):
        sub = log[start:start + 2500]
        dsub = diag[start:start + 2500]
        if not sub:
            continue
        frames = len(sub) * 4
        rew = 3600.0 * sum(float(r["reward"]) for r in sub) / frames
        q = finite([r["q_max"] for r in sub])
        loss = finite([r["loss"] for r in sub])
        hot_w = finite([r["W_frac_hot"] for r in sub])
        hot_u = finite([r["U_frac_hot"] for r in sub])
        eps = float(dsub[-1]["epsilon"]) if dsub else float("nan")
        out.append(f"| {start*4}–{(start+len(sub))*4} | {eps:.3f} | {rew:.1f} | "
                   f"{np.median(q):.3g} | {np.median(loss):.3g} | "
                   f"{np.mean(hot_w):.4g} | {np.mean(hot_u):.4g} |")
    out.append("")

    if wrows:
        frames = sorted({int(r["frame"]) for r in wrows})
        last = [r for r in wrows if int(r["frame"]) == frames[-1]]
        p_i = np.asarray([float(r["p_i"]) for r in last])
        t_full = np.asarray([float(r["t_snr_max"]) for r in last])
        t_active = np.asarray([float(r["active_t_snr_q90"]) for r in last])
        out.append(f"### W support at frame {frames[-1]}\n")
        out.append(f"- rows selected at least once: **{float(np.mean(p_i > 0)):.3f}** of 3200")
        out.append("- `p_i` quantiles (50/90/99/max): " +
                   "/".join(f"{x:.4g}" for x in np.percentile(p_i, [50, 90, 99, 100])))
        out.append("- full `t_snr` row-max quantiles (50/90/99/max): " +
                   "/".join(f"{x:.4g}" for x in np.percentile(t_full, [50, 90, 99, 100])))
        out.append("- active-only `t_snr` row-q90 quantiles (50/90/99/max): " +
                   "/".join(f"{x:.4g}" for x in np.percentile(t_active, [50, 90, 99, 100])))
        out.append("")
    out.append("")


def random_baseline(path, out):
    if not os.path.exists(path):
        return
    dt = np.dtype([("game", "<i4"), ("taken_action", "<i4"), ("raw_reward", "<i4"),
                   ("done", "<i4"), ("agent_action", "<i4"), ("crc", "<u4")])
    arr = np.fromfile(path, dtype=dt)
    if len(arr) == 0:
        return
    out.append("## Random baseline (harness `agent_random`, asterix 100k frames)\n")
    out.append(f"- overall reward/min: **{3600.0 * arr['raw_reward'].sum() / len(arr):.1f}**")
    blocks = []
    for start in range(0, len(arr), 10000):
        sub = arr[start:start + 10000]
        if len(sub):
            blocks.append(3600.0 * sub["raw_reward"].sum() / len(sub))
    out.append("- 10k-frame block reward/min: " +
               ", ".join(f"{v:.1f}" for v in blocks))
    out.append("")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--acorn-dir", default=os.path.join(
        ROOT, "atari_benchmark", "atari_results", "diag_acorn_asterix", "0"))
    p.add_argument("--adam-dir", default=os.path.join(
        ROOT, "atari_benchmark", "atari_results", "diag_adam_asterix", "0"))
    p.add_argument("--random-frames", default=os.path.join(
        ROOT, "atari_benchmark", "atari_results", "fps_random", "0", "atari_frames.i32"))
    p.add_argument("--out", default=os.path.join(ROOT, "results", "diag_summary.md"))
    args = p.parse_args()

    out = ["# Step 0 diagnostics summary\n"]
    random_baseline(args.random_frames, out)
    summarize_run("ACORN diagnostics", args.acorn_dir, out)
    summarize_run("Adam diagnostics", args.adam_dir, out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
