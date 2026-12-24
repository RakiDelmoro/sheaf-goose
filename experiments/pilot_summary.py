#!/usr/bin/env python3
"""Compare short Step 1/2 pilot runs (kappa and head-balance sweeps)."""

import argparse
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RESULTS = os.path.join(ROOT, "atari_benchmark", "atari_results")


def load_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def finite(vals):
    a = np.asarray(vals, dtype=np.float64)
    return a[np.isfinite(a)]


def med(rows, key):
    v = finite([r.get(key, "nan") for r in rows])
    return float(np.median(v)) if v.size else float("nan")


def mean(rows, key):
    v = finite([r.get(key, "nan") for r in rows])
    return float(np.mean(v)) if v.size else float("nan")


def one(run, results_root):
    d = os.path.join(results_root, run, "0")
    if not os.path.isfile(os.path.join(d, "log.csv")):
        return None
    log = load_csv(os.path.join(d, "log.csv"))
    diag = load_csv(os.path.join(d, "diagnostics.csv"))
    wpath = os.path.join(d, "diagnostics_w_rows.csv")
    wrows = load_csv(wpath) if os.path.isfile(wpath) else []
    frames = len(log) * 4
    reward_min = 3600.0 * sum(float(r["reward"]) for r in log) / frames
    last = log[-2500:]
    last_reward = 3600.0 * sum(float(r["reward"]) for r in last) / (len(last) * 4)
    out = {
        "run": run,
        "reward_min": reward_min,
        "last_reward_min": last_reward,
        "W_hot_mean": mean(log, "W_frac_hot"),
        "W_hot_max": float(np.max(finite([r["W_frac_hot"] for r in log]))) if log else float("nan"),
        "U_hot_mean": mean(log, "U_frac_hot"),
        "conv_hot_mean": np.mean([mean(log, f"{g}_frac_hot") for g in ("conv1", "conv2", "conv3")]),
        "W_w_start": float(log[0]["W_mean_abs_w"]),
        "W_w_end": float(log[-1]["W_mean_abs_w"]),
        "conv1_w_start": float(log[0]["conv1_mean_abs_w"]),
        "conv1_w_end": float(log[-1]["conv1_mean_abs_w"]),
        "U_alpha_end": float(log[-1]["U_mean_alpha"]),
        "W_alpha_end": float(log[-1]["W_mean_alpha"]),
        "W_abs_g_med": med(diag, "W_grad_norm"),
        "W_beta_std_end": float(diag[-1]["W_beta_std"]),
        "W_beta_changed_end": float(diag[-1]["W_frac_beta_changed"]),
        "U_beta_std_end": float(diag[-1]["U_beta_std"]),
        "U_beta_changed_end": float(diag[-1]["U_frac_beta_changed"]),
        "W_h_end": float(diag[-1]["W_mean_abs_h"]),
        "U_h_end": float(diag[-1]["U_mean_abs_h"]),
        "W_active_t_mean": mean(diag, "W_active_t_snr_mean"),
        "W_active_frac_hot": mean(diag, "W_active_frac_ge_kappa"),
        "q_grad_W_med": med(diag, "q_grad_norm_W"),
        "gvf_grad_W_med": med(diag, "gvf_grad_norm_W"),
        "q_grad_U_med": med(diag, "q_grad_norm_U"),
        "gvf_grad_U_med": med(diag, "gvf_grad_norm_U"),
        "q_share_W": float(np.mean(finite(
            [1.0 if float(r["q_grad_norm_W"]) > float(r["gvf_grad_norm_W"]) else 0.0
             for r in diag if r["q_grad_norm_W"] not in ("", "nan")]
        ))) if diag else float("nan"),
        "qmax_med": med(diag, "q_max"),
        "qmax_last": float(diag[-1]["q_max"]),
        "loss_med": med(diag, "loss"),
        "W_rows_active_frac": float("nan"),
    }
    if wrows:
        f_last = max(int(r["frame"]) for r in wrows)
        lastw = [r for r in wrows if int(r["frame"]) == f_last]
        p = finite([r["p_i"] for r in lastw])
        out["W_rows_active_frac"] = float(np.mean(p > 0)) if p.size else float("nan")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--results-root", default=DEFAULT_RESULTS)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    rows = []
    for run in args.runs:
        r = one(run, args.results_root)
        if r is not None:
            rows.append(r)
    if not rows:
        raise SystemExit("no runs found")
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                vals.append(f"{v:.4g}" if abs(v) < 1e4 else f"{v:.3e}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
