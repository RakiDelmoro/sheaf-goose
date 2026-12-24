#!/usr/bin/env python3
"""Run one ACORN/Adam agent on the unmodified GMAtari harness.

Usage:
  python runner.py --game asterix --frames 100000 --seed 0 \
      --optimizer acorn --config configs/ec.yaml

For a game sequence, pass a comma-separated --game list; --frames is then the
number of frames per game cycle (E-A: --game asterix,breakout,asterix --frames 40000).
The harness' atari_bench.py is invoked as a subprocess and is never modified.
"""

import argparse
import os
import subprocess
import sys
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
HARNESS_DIR = os.path.join(ROOT, "atari_benchmark")
DEFAULT_OUT_ROOT = os.path.join(HARNESS_DIR, "atari_results")

RUNNER_ONLY_KEYS = {"name", "description", "experiment", "runner_notes", "game_sequence"}


def _fmt_agent_value(v):
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    return str(v)


def main(argv=None):
    p = argparse.ArgumentParser(description="Run ACORN on GMAtari harness")
    p.add_argument("--game", required=True, help="game name or comma-separated cycle sequence")
    p.add_argument("--frames", type=int, required=True, help="frames (per game if a cycle sequence)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--optimizer", choices=["acorn", "adam", "streamq"], default=None)
    p.add_argument("--config", default=os.path.join("configs", "default.yaml"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None,
                   help="override config device (auto selects CUDA when available)")
    p.add_argument("--experiment", default=None, help="experiment directory name under atari_results")
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--extra-frames-without-reward", type=int, default=18000)
    args, rest = p.parse_known_args(argv)

    config_path = args.config
    if not os.path.isabs(config_path) and not os.path.isfile(config_path):
        config_path = os.path.join(ROOT, config_path)
    with open(config_path) as fh:
        config = yaml.safe_load(fh) or {}
    config = {k: v for k, v in config.items() if k not in RUNNER_ONLY_KEYS}

    optimizer = args.optimizer or str(config.get("optimizer", "acorn")).lower()
    config["optimizer"] = optimizer
    if args.device:
        config["device"] = args.device
    games = [g.strip() for g in args.game.split(",") if g.strip()]
    if not games:
        raise SystemExit("empty --game")

    if len(games) > 1:
        cycles = len(games)
        cycle_frames = args.frames
        total_frames = cycle_frames * cycles
        game_tag = "-".join(games)
    else:
        cycles = 1
        cycle_frames = args.frames
        total_frames = args.frames
        game_tag = games[0]

    config_stem = os.path.splitext(os.path.basename(config_path))[0]
    experiment = args.experiment or f"{config_stem}_{optimizer}_{game_tag}"
    instance_dir = os.path.join(args.out_root, experiment, str(args.seed))
    os.makedirs(instance_dir, exist_ok=True)

    # pass cycle metadata to the agent (harness forwards unknown --key value pairs)
    agent_args = dict(config)
    agent_args["acorn_cycle_frames"] = cycle_frames
    agent_args["acorn_game_names"] = ",".join(games)
    agent_args["optimizer"] = optimizer

    cmd = [
        sys.executable,
        os.path.join(HARNESS_DIR, "atari_bench.py"),
        "agent",
        # instance_id also offsets the game-cycle start in atari_bench.py;
        # keep it 0 for a fixed game order and pass the run seed via seed_base.
        "--instance_id", "0",
        "--seed_base", str(args.seed),
        "--instance_dir", instance_dir,
        "--sticky", "0.25",
        "--reduce_action_set", "0",
        "--max_frames_without_reward", str(args.extra_frames_without_reward),
        "--save_model", "1",
    ]
    if len(games) > 1:
        cmd += ["--cycle_games", *games, "--cycles", str(cycles), "--cycle_frames", str(cycle_frames)]
    else:
        cmd += ["--game", games[0], "--cycles", str(cycles), "--cycle_frames", str(cycle_frames)]
    for k, v in agent_args.items():
        cmd += [f"--{k}", _fmt_agent_value(v)]
    cmd += rest

    env = os.environ.copy()
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([ROOT, HARNESS_DIR] + ([pp] if pp else []))
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    print(f"[runner] config={config_path}")
    print(f"[runner] optimizer={optimizer} devices={config.get('device', 'auto')} games={games} frames={total_frames} seed={args.seed}")
    print(f"[runner] instance_dir={instance_dir}")
    print("[runner] cmd: " + " ".join(cmd))
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if rc != 0:
        print(f"[runner] harness failed with exit code {rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
