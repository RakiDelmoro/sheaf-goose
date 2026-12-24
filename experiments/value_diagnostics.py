#!/usr/bin/env python3
"""Analyze Q-value quality, epsilon effects, and longer target-network runs."""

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


def finite(vals):
    a = np.asarray(vals, dtype=np.float64)
    return a[np.isfinite(a)]


def load_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def block_rewards(rows, block=2500):
    out = []
    for i in range(0, len(rows), block):
        sub = rows[i:i + block]
        if sub:
            out.append(3600.0 * sum(float(r["reward"]) for r in sub) / (len(sub) * 4))
    return out


def q_diagnostics(exp, seeds=3):
    out = []
    for s in range(seeds):
        d = os.path.join(RES, exp, str(s))
        lp = os.path.join(d, "log.csv")
        if not os.path.isfile(lp):
            continue
        rows = load_rows(lp)
        qmax = finite([float(r["q_max"]) for r in rows])
        qch = finite([float(r["q_chosen"]) for r in rows])
        tgt = finite([float(r["target"]) for r in rows])
        delta = finite([float(r["delta_q"]) for r in rows])
        # Monte-Carlo return along the logged trajectory (eoe 2/3 terminal; eoe 1 not terminal).
        gamma = 0.99
        mc = np.zeros(len(rows), dtype=np.float64)
        running = 0.0
        for i in range(len(rows) - 1, -1, -1):
            r = float(rows[i]["reward"])
            eoe = int(float(rows[i]["end_of_episode"] or 0))
            if eoe in (2, 3):
                running = r
            else:
                running = r + gamma * running
            mc[i] = running
        mc_pairs = [(float(rows[i]["q_chosen"]), mc[i]) for i in range(len(rows))
                    if rows[i]["q_chosen"] not in ("", "nan")]
        if mc_pairs:
            ma = np.asarray(mc_pairs, dtype=np.float64)
            mc_corr = float(np.corrcoef(ma[:, 0], ma[:, 1])[0, 1]) if np.std(ma[:, 0]) > 0 and np.std(ma[:, 1]) > 0 else float("nan")
        else:
            mc_corr = float("nan")
        # greedy equality: chosen action's Q close to max Q (behavior epsilon-greedy)
        greedy_frac = float(np.mean([abs(q - m) < 1e-9 for q, m in zip(qch, qmax)])) if len(qmax) else float("nan")
        # correlation between q_max and target (both at decision rows)
        pairs = [(float(r["q_max"]), float(r["target"])) for r in rows
                 if r["q_max"] not in ("", "nan") and r["target"] not in ("", "nan")]
        if pairs:
            a = np.asarray(pairs, dtype=np.float64)
            corr = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]) if np.std(a[:, 0]) > 0 and np.std(a[:, 1]) > 0 else float("nan")
        else:
            corr = float("nan")
        dp = os.path.join(d, "diagnostics.csv")
        margin_med = std_med = float("nan")
        if os.path.isfile(dp):
            drows = load_rows(dp)
            m = finite([float(r["q_margin"]) for r in drows if r.get("q_margin") not in (None, "", "nan")])
            sd = finite([float(r["q_std"]) for r in drows if r.get("q_std") not in (None, "", "nan")])
            margin_med = float(np.median(m)) if m.size else float("nan")
            std_med = float(np.median(sd)) if sd.size else float("nan")
        out.append({
            "seed": s,
            "blocks": block_rewards(rows),
            "qmax_med": float(np.median(qmax)) if qmax.size else float("nan"),
            "qmax_max": float(np.max(qmax)) if qmax.size else float("nan"),
            "q_margin_med": margin_med,
            "q_std_med": std_med,
            "target_med": float(np.median(tgt)) if tgt.size else float("nan"),
            "delta_med": float(np.median(delta)) if delta.size else float("nan"),
            "zero_delta_frac": float(np.mean(np.abs(delta) < 1e-6)) if delta.size else float("nan"),
            "greedy_frac": greedy_frac,
            "q_target_corr": corr,
            "q_mc_corr": mc_corr,
            "U_w_end": float(rows[-1]["U_mean_abs_w"]),
        })
    return out


def random_blocks(path, n_frames=100000, block_frames=10000):
    arr = np.fromfile(path, dtype=RAND_DTYPE)
    n = min(n_frames, len(arr))
    return [
        3600.0 * arr[i:i + block_frames]["raw_reward"].sum() / block_frames
        for i in range(0, n, block_frames) if i + block_frames <= n
    ]


def main():
    lines = []
    for label, exp in (
        ("target ACORN 40k annealed", "target_acorn_asterix"),
        ("target ACORN 40k fixed eps .05", "target_eps005_acorn_asterix"),
        ("target ACORN 40k fixed eps .5", "target_eps050_acorn_asterix"),
        ("target ACORN 100k annealed", "target100k_acorn_asterix"),
        ("target ACORN 40k lambda_gvf=0", "target_lgvf0_acorn_asterix"),
        ("target ACORN 40k conv-adam", "target_convadam_acorn_asterix"),
        ("target ACORN 40k breakout", "target_breakout_acorn_breakout"),
        ("Stream-X baseline 40k asterix", "streamq_baseline_asterix"),
    ):
        runs = q_diagnostics(exp)
        if not runs:
            continue
        lines.append(f"## {label}")
        lines.append("| seed | blocks | qmax med | q_margin med | q_std med | target med | delta med | greedy frac | corr(q_max,target) | corr(q_chosen,MC) | U end |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in runs:
            b = ", ".join(f"{x:.0f}" for x in r["blocks"])
            lines.append(
                f"| {r['seed']} | {b} | {r['qmax_med']:.2f} | {r['q_margin_med']:.3g} | "
                f"{r['q_std_med']:.3g} | {r['target_med']:.2f} | "
                f"{r['delta_med']:.2f} | {r['greedy_frac']:.3f} | {r['q_target_corr']:.3f} | "
                f"{r['q_mc_corr']:.3f} | {r['U_w_end']:.4f} |"
            )
        lines.append("")

    for rand_name in ("rand_asterix", "rand_breakout"):
        rblocks = []
        for s in range(3):
            p = os.path.join(RES, rand_name, str(s), "atari_frames.i32")
            if os.path.isfile(p):
                rblocks.extend(random_blocks(p))
        if rblocks:
            a = np.asarray(rblocks)
            label = rand_name.replace("rand_", "random ") + " all 10k blocks"
            lines.append(f"## {label}")
            lines.append(f"mean {a.mean():.1f}, std {a.std():.1f}, min {a.min():.0f}, max {a.max():.0f}")
    text = "\n".join(lines)
    print(text)
    out = os.path.join(ROOT, "results", "value_diagnostics.md")
    with open(out, "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
