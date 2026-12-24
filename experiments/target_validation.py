#!/usr/bin/env python3
"""Summarize 3-seed target-network ACORN/Adam pilots vs random baseline."""

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "atari_benchmark", "atari_results")
RAND_DTYPE = np.dtype([
    ("game", "<i4"), ("taken_action", "<i4"), ("raw_reward", "<i4"),
    ("done", "<i4"), ("agent_action", "<i4"), ("crc", "<u4"),
])


def blocks_from_log(path, n_blocks=4):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for i in range(n_blocks):
        sub = rows[i * 2500:(i + 1) * 2500]
        if not sub:
            break
        out.append(3600.0 * sum(float(r["reward"]) for r in sub) / (len(sub) * 4))
    return out, rows


def finite(vals):
    a = np.asarray(vals, dtype=np.float64)
    return a[np.isfinite(a)]


def target_run(exp, seed):
    d = os.path.join(RES, exp, str(seed))
    log_path = os.path.join(d, "log.csv")
    if not os.path.isfile(log_path):
        return None
    blocks, rows = blocks_from_log(log_path)
    diag_path = os.path.join(d, "diagnostics.csv")
    qmax = []
    qshare = []
    if os.path.isfile(diag_path):
        with open(diag_path, newline="") as fh:
            diag = list(csv.DictReader(fh))
        qmax = finite([float(r["q_max"]) for r in diag])
        qshare = finite([
            1.0 if float(r["q_grad_norm_W"]) > float(r["gvf_grad_norm_W"]) else 0.0
            for r in diag
            if r["q_grad_norm_W"] not in ("", "nan")
            and r["gvf_grad_norm_W"] not in ("", "nan")
        ])
    last = rows[-1]
    return {
        "seed": seed,
        "blocks": blocks,
        "last": blocks[-1] if blocks else float("nan"),
        "qmax_med": float(np.median(qmax)) if qmax.size else float("nan"),
        "qshare": float(np.mean(qshare)) if qshare.size else float("nan"),
        "U_w": float(last["U_mean_abs_w"]),
        "conv1_w": float(last["conv1_mean_abs_w"]),
        "W_beta_std": float(last.get("W_beta_std", "nan")) if last.get("W_beta_std") else float("nan"),
    }


def random_runs():
    rows = []
    for seed in range(3):
        p = os.path.join(RES, "rand_asterix", str(seed), "atari_frames.i32")
        if not os.path.isfile(p):
            continue
        arr = np.fromfile(p, dtype=RAND_DTYPE)
        blocks = [3600.0 * arr[i * 10000:(i + 1) * 10000]["raw_reward"].sum() / 10000.0
                  for i in range(100000 // 10000)]
        rows.append({"seed": seed, "blocks100": blocks, "first40": blocks[:4]})
    return rows


def main():
    lines = []
    for opt in ("acorn", "adam"):
        exp = f"target_{opt}_asterix"
        runs = [target_run(exp, s) for s in range(3)]
        runs = [r for r in runs if r]
        if not runs:
            continue
        lines.append(f"## {opt.upper()} target network 40k")
        lines.append("| seed | blocks (10k frames) | last | qmax med | qshare | U |w| | conv1 |w| |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in runs:
            blocks = ", ".join(f"{b:.0f}" for b in r["blocks"])
            lines.append(
                f"| {r['seed']} | {blocks} | {r['last']:.0f} | {r['qmax_med']:.2f} | "
                f"{r['qshare']:.3f} | {r['U_w']:.4f} | {r['conv1_w']:.4f} |"
            )
        last = [r["last"] for r in runs]
        lines.append(f"\nlast-block mean {np.mean(last):.1f}, range {min(last):.0f}-{max(last):.0f}")
        lines.append("")
    rr = random_runs()
    if rr:
        lines.append("## random baseline (100k frames per seed)")
        lines.append("| seed | first 40k blocks | 100k mean | 100k min-max |")
        lines.append("|---|---|---:|---:|")
        for r in rr:
            first = ", ".join(f"{b:.0f}" for b in r["first40"])
            allb = np.asarray(r["blocks100"])
            lines.append(
                f"| {r['seed']} | {first} | {allb.mean():.0f} | {allb.min():.0f}-{allb.max():.0f} |"
            )
        all_blocks = np.concatenate([np.asarray(r["blocks100"]) for r in rr])
        lines.append(
            f"\nall random 10k blocks: mean {all_blocks.mean():.1f}, std {all_blocks.std():.1f}, "
            f"min {all_blocks.min():.0f}, max {all_blocks.max():.0f}"
        )
    text = "\n".join(lines)
    print(text)
    out = os.path.join(ROOT, "results", "target_validation.md")
    with open(out, "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
