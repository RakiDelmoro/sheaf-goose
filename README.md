# ACORN on GMAtari

This is ACORN on the GMAtari harness. It is not a GMAtari benchmark score (which requires 32 games x 400k frames x >= 4 seeds). No replay, no parallel environments, no evaluation episodes.

The harness is the unmodified `Keen-Technologies/atari_benchmark` repository
(`v0.1.0`, commit `bb796ec`) in `atari_benchmark/`. The harness owns ALE, the
60 Hz interaction loop, sticky actions (`p=0.25`), episode boundaries, forced
resets, game switching, and binary logging. This project adds only the agent,
its tests, the runner, experiment configs, and plotting scripts.

## What is implemented

- `agent.py`: `Agent` implementing the exact GMAtari `BenchmarkAgent` interface
  (`__init__(directory, seed, num_actions, total_frames, **kwargs)` and
  `frame(observation_rgb8, reward, end_of_episode, *, eval_mode=False, **kwargs)`).
  - preprocessing: RGB -> luminance `0.299 R + 0.587 G + 0.114 B` in `[0,1]`,
    bilinear resize to `84x84`, `diff = img - img_prev` (zeros on frame 0),
    stack `[img, diff]`.
  - conv stem: three `Conv2d(3, padding=1, bias=False) + ReLU + MaxPool2d(2)`
    layers `2->16->32->32`, flatten to `z in R^3200`.
  - deterministic k-WTA with fixed Hamming weight `k=60`: forward value is
    exactly a 0/1 mask with 60 ones; ties break to the lowest index. The conv
    stem receives gradient through a straight-through k-WTA (forward mask is
    exact; selected entries pass gradient). There is no other encoder
    objective, no 4-frame stack, and no batch/learned normalization.
  - ACORN groups `conv1`, `conv2`, `conv3`, `W [3200,128]`, `U [128,30]`, each
    with five same-shape tensors `w` (N(0,0.01)), `beta` (`log(alpha0)`),
    `h`, `mu`, `sq`.
  - update order per decision step: `g = sum_h lambda_h * delta_h * phi_h`
    (`delta = target - prediction`), `z = g*h`, `theta = eta_theta/(sqrt(sq)+1e-8)`
    using the previous `sq`, beta candidate + clip, whole-tensor `mu/sq` EMA
    update, `t_snr = |mu|/sqrt(max(sq-mu^2, 1e-16))`, `hot = t_snr >= kappa`,
    `w/h/beta` update only on `hot`, overshoot bound on U/W.
  - `W` and `U` are the only ACORN groups with head-shaped `phi_eff`:
    `phi_eff=x` for U and `phi_eff=outer(s,u_h)` for W. The conv-stem overshoot
    bound is intentionally skipped (as permitted by the spec) and its
    eligibility decay uses unit `phi_eff`; this is recorded in
    `agent_notes.json` in each run directory and noted here.
  - 18 Q heads and 12 GVF heads (`G0..G4` rewards at gammas
    `{0,0.5,0.9,0.99,0.999}`, `G5` life-loss indicator, `G6` game-over
    indicator, `G7` scaled mean `|img_t-img_{t-1}|`, `G8` nonzero-reward
    indicator, `G9..G11` three fixed random projections of the next `s`).
  - decision cadence: decide every 4 emulator frames, repeat the action on the
    other 3 frames, accumulate the 4-frame reward. Action is computed before
    any update triggered by that decision step.
  - n-step `n=3` targets with `end_of_episode==1` NOT truncating and
    `end_of_episode in {2,3}` truncating with zero bootstrap. The small
    ring buffer holds only the transitions needed for the n-step target; it is
    **not replay**.
  - `eval_mode=True` is inference only: no parameter updates, no learning
    state updates, same forward pass.
  - bit-reproducible from `seed` (torch manual seed + cuda seeds, numpy
    `default_rng`, deterministic cuDNN, `CUBLAS_WORKSPACE_CONFIG` in runner).

## ACORN-PS extension (shared architecture + streaming predictive learning)

`configs/acorn_ps.yaml` defines the new controlled architecture and algorithm
used for the next GMAtari runs. It is selected with the same runner/agent
interface; the original v3.0 defaults remain unchanged for the historical
experiments.

Shared architecture (`configs/acorn_ps.yaml`):

- `conv_channels: [32, 64, 64]`, per-sample LayerNorm, LeakyReLU, three pools
  -> dense `z` in `R^6400`, deterministic k-WTA `k=120` -> `s`.
- `W [6400, 256]`, per-sample LayerNorm + LeakyReLU, `U [256, 18]`.
- `num_gvf: 0`: the 12 GVF heads (including random projections) are removed
  from this architecture; all algorithms use the same Q-only readout.
- Online observation normalization, reward-trace scaling, ERK sparse init,
  and conv trust region are shared setup, not the algorithm novelty.
- A streaming self-predictive representation loss (`use_spr: 1`) predicts the
  current latent from the oldest transition's latent through the n-step
  action ring buffer, using a momentum target projection. It is applied to the
  conv encoder with an orthogonalized component relative to the RL gradient.
  The ring buffer is limited to `n_step` transitions and is not replay.

ACORN-PS algorithm additions (`agent.py`):

- `evidence_gate: 1`: active-conditioned, shrinkage-adjusted `t_snr` gate
  using active-only gradient EMA/count, so sparse `W` rows can acquire
  evidence instead of being permanently frozen at the global sparsity rate.
- `surprise_reopen: 1`: transient gate relaxation for
  `surprise_window_decisions` after `end_of_episode == 3` or a large TD-target
  surprise; this is the nonstationary reopening mechanism.
- `target_network: 1`, normalized signals, and conv trust bounds keep the
  stream numerically stable.

## Tests

```bash
python -m pytest -q
```

`tests/test_acorn.py` implements T1–T8 from the spec:
T1 shapes, T2 k-WTA exactness/tie determinism, T3 no NaN/Inf over 10k random
and zero-gradient steps, T4 linear-regression sign test with heterogeneous
learned alphas, T5 gate behaviour (noise cold, consistent signal hot), T6
boundaries/first frame, T7 action-before-update no-leak ordering, T8 seed
determinism over 1000 actions.

## Fresh clone setup

```bash
git clone https://github.com/RakiDelmoro/sheaf-goose.git
cd sheaf-goose
git submodule update --init --recursive
# in the devcontainer image PyTorch is preinstalled
uv venv --system-site-packages
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest -q
```

The unmodified GMAtari harness is a submodule at `atari_benchmark/` pinned to
`bb796ec0cc5fb0fe9de9987cb8a26366cc5841dd`.

## Running
 
```bash
# single game
python runner.py --game asterix --frames 100000 --seed 0 \
    --optimizer acorn --config configs/ec.yaml

# E-A game sequence (40k frames per game)
python runner.py --game asterix,breakout,asterix --frames 40000 --seed 0 \
    --optimizer acorn --config configs/ea.yaml \
    --experiment ea_acorn_asterix-breakout-asterix
```

The runner invokes `atari_benchmark/atari_bench.py` as a subprocess and writes
the harness binary logs and agent CSV logs under
`atari_benchmark/atari_results/<experiment>/<seed>/`. Per-decision logs include
`frame, decision_step, game_id, action, reward, end_of_episode, q_max,
q_chosen, target, delta_q, gvf_err_0..11, loss, updated`, plus per-group
`mean|g|, mean(t_snr), frac_hot, mean/median/p10/p90(alpha), mean|w|`.
Every 500 frames a W t_snr/alpha quantile snapshot is written to
`w_histograms.csv`; wall-clock fps is logged every 10k frames to `fps.csv`.
For speed, per-decision group statistics for large tensors use a deterministic
stride subsample; algorithm state and 500-frame histograms are not subsampled
for updates (the histogram uses a deterministic 16k-element sample for the
quantile calculation).

Measured results and the honest comparison are in `RESULTS.md`; plots and
summary CSVs are written to `results/`.

## Experiments

- `experiments/ea_plot.py`: E-A reopening plot (`results/ea_plot.png`) and
  log-spaced switch-bin CSV (`results/ea_summary.csv`), plus the headline cold→hot
  fraction from `reopen_events.csv`.
- `experiments/eb_plot.py`: E-B fraction of synapses with `t_snr >= kappa`.
- `experiments/ec_plot.py`: E-C ACORN vs Adam reward-per-minute learning curve
  (mean ± range over 3 seeds).
- `experiments/e_e_fragility.py`: E-E standalone weight-flipping theta
  fragility test on CPU.
- E-D ablations are configs `configs/ed1_no_gate.yaml` through
  `configs/ed5_no_conv.yaml` (run with `runner.py`).
  - E-D(5) replaces the conv stem with a constant zero feature vector, so the
    policy has no visual information (expected random performance).
  - E-D(4) uses `conv_optimizer: adam`, updating the conv stem with Adam while
    ACORN updates W/U.

## Environment and hardware portability

The code is device-agnostic. Every config uses `device: auto`, which selects
CUDA when available and otherwise falls back to CPU. `runner.py` also accepts
`--device {auto,cpu,cuda}` to override a config. The agent logs its selected
device (`[agent] device=...`) and writes it to `agent_notes.json`.

- CPU-only machines can run tests and smoke checks; full Atari training will
  be much slower.
- NVIDIA machines need a PyTorch build compatible with the local driver/GPU
  (for RTX 50-series/sm_120, use cu128 or newer).
- `requirements.txt` pins the non-PyTorch dependencies. Install PyTorch
  separately for your machine, for example:

```bash
# CUDA build (choose the index matching your driver/GPU)
pip install torch --index-url https://download.pytorch.org/whl/cu128
# or CPU-only build
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Check the environment before a long run:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

The devcontainer image `nvcr.io/nvidia/pytorch:24.01-py3` is a convenience
used for the original experiments. It preinstalled PyTorch `2.2.0a0`, which is
incompatible with NumPy 2.x; this repo therefore pins `numpy==1.26.4` and
`ale-py==0.12.1`. On a different machine, use a PyTorch/NumPy pair compatible
with that machine's GPU and driver.

## What would falsify the design

- **E-A shows no reopening**: the fraction of cold synapses that become hot at
  a switch is ~ the background rate => the gate is a permanent amputation =>
  the design is dead.
- **E-C**: ACORN ~= Adam within seed noise => the whole thing is Adam with
  extra bookkeeping.
- **E-D(1)**: removing the t_snr gate makes no difference => the gate is
  decoration.
- **E-D(5)**: removing the conv stem gives random performance => confirmed:
  no convolution, no policy; and therefore no score claim is meaningful.

No claim in this repository is a comparison to the GMAtari paper's Table 2.
