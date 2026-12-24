# ACORN on GMAtari — Session Context / Handoff

Last updated: 2026-12-24

## Project goal

Research **ACORN** inside the unmodified **GMAtari** harness
(`https://github.com/Keen-Technologies/atari_benchmark`, cloned in
`atari_benchmark/`, commit `bb796ec`, v0.1.0).

Research question:

- Does ACORN's per-synapse learned step size + signal-to-noise gate learn
  usefully from a **single Atari stream** (batch size 1, no replay, no parallel
  environments)?
- Does it notice when the world changes (game switch `end_of_episode == 3`):
  do settled/cold synapses reopen?
- The new algorithm goal is **ACORN-PS**:
  - **streaming**: learns live from one continuous GMAtari stream;
  - **sample efficient**: beat random / Stream-X+SPR / Adam at the same
    GMAtari frame budget, targeting **400k frames (100k decisions)** first,
    with 2M frames as fallback. 100k frames is a smoke/stretch scale.

Harness is not modified. Harness owns ALE, 60 Hz loop, sticky actions
(`p=0.25`), episode boundaries, game switching, and binary logs. Our project
adds agent/config/runner/tests/plots only.

**Do not claim a GMAtari benchmark score** from single-game runs. GMAtari
benchmark score needs 32 games × 400k frames × ≥4 seeds. The required README
disclaimer is present.

## Environment

- GPU: Quadro RTX 4000 8 GB, CUDA works. PyTorch/NumPy workaround: PyTorch
  `2.2.0a0` with NumPy `1.26.4`, `ale-py==0.12.1`.
- Harness random/scratch probe: random agent on `asterix` 100k frames was
  ~4,347 wall fps (~4,050 harness-reported). This is harness-only speed; our
  learnable agent is much slower.
- ACORN/ACORN-PS wall speed ~60–90 fps on this GPU, depending on architecture
  and concurrent processes.

## Code map

| path | purpose |
|---|---|
| `agent.py` | `Agent(BenchmarkAgent)`: preprocessing, conv stem, k-WTA, ACORN groups, targets, SPR, evidence gate, surprise reopening, logging |
| `runner.py` | launches unmodified harness subprocess; `--game --frames --seed --optimizer {acorn,adam,streamq} --config` |
| `configs/acorn_ps.yaml` | new shared ACORN-PS architecture + algorithm config |
| `configs/adam_ps.yaml` | same shared architecture, Adam+SPR baseline |
| `configs/streamq_ps.yaml` | same shared architecture, Stream-Q+SPR baseline |
| `configs/*` | historical v3.0 / diagnostic configs (keep for reference) |
| `tests/test_acorn.py` | original T1–T8 tests from spec v3.0 |
| `tests/test_acorn_ps.py` | new ACORN-PS shape/SPR/evidence-gate tests |
| `runner.py` | already described |
| `experiments/` | plotting/analyzer scripts for E-A/E-B/E-C/E-E/value diagnostics |
| `results/` | generated plots, CSVs, summaries |
| `README.md` | protocol, architecture, ACORN-PS description, falsification criteria |
| `RESULTS.md` | measured results and honest verdicts |
| `SESSION_CONTEXT.md` | this handoff file |

`atari_benchmark/` is the nested unmodified harness clone (separate git repo).
`atari_benchmark/atari_results/` contains run logs and is not intended as
source control content.

## What was already run and found (historical v3.0 baselines)

These used the original tiny architecture:
`conv 16/32/32 -> 3200 -> k-WTA(k=60) -> W 3200x128 -> U 128x30`
with 12 GVF heads.

### 1. E-A reopening (`asterix -> breakout -> asterix`, 40k/game, 3 seeds)

Headline cold→hot fraction within 5000 frames of switch:

- switch 1: **3.08%, 3.25%, 1.43%**
- switch 2: **0.00%, 0.04%, 0.03%**

Gate was mostly closed at spec `kappa=1.0`; `W` was effectively frozen.

### 2. E-C ACORN vs Adam (100k, 3 seeds)

- ACORN final cumulative reward/min **713.05** (range 560.84–803.37)
- Adam **561.47** (range 519.16–629.05)
- Honest interpretation: neither learned a useful policy; ACORN stayed stable
  partly because it barely updated. Adam Q values were not exploding; they
  learned values around raw reward scale but policy reward degraded.

### 3. Step 0 diagnostics (40k asterix, ACORN vs Adam)

Key findings:

- `W_frac_hot` was 0 for entire ACORN run; `W` weights did not change.
- Even active-only `W` `t_snr` was ~0.10 (p90 ~0.18), below old `kappa=1.0`.
- GVF heads dominated ACORN gradient: median Q loss `2.4e-5`, GVF sum `0.25`;
  GVF grad norm larger than Q on ~96% steps.
- `beta` barely moved (U ~2.7% entries changed; W essentially unchanged).
- Adam Q values finite around raw reward scale (~50–180), died later as greedy
  policy; not numerical divergence.
- Support nonuniform: only ~46% W rows ever active in ACORN, ~18% in Adam.

### 4. Gate / head-balance / trust-region pilots (40k)

- Lowering `kappa` (`0.5, 0.2, 0.1, 0.05`) opened gate but conv exploded
  (`1e12–1e17`, NaN) because conv had no trust bound.
- Conv trust region (`eta=0.05`, grad clip 10, weight clamp ±1) fixed conv
  runaway.
- Lowering `lambda_gvf` (0.02 / 0.002) made Q dominate gradient and `beta`
  move, but Q/U bootstrapping became unstable (`q_max` up to 193k, loss huge).
- Target network fixed Q/U runaway and stabilized runs, but reward did not
  reliably exceed random. 40k target-network last block 1080 was inside random
  variation; 3-seed mean below random.
- Fixed epsilon/exploration diagnostics: greedy actions on Q were worse than
  random; Q vs Monte-Carlo return correlation weak (~0.0–0.2).
- `lambda_gvf=0`, conv-via-Adam, and breakout pilots did not establish useful
  policy learning. Breakout apparent reward gain was fixed initial action bias.
- E-E fragility: best `eta_theta` shifts ~10× for 10× target scale (exactly one
  order, not less than one).
- Stream-X-style baseline (online normalization, reward trace scaling,
  LayerNorm, ERK sparse init, StreamingOptimizer) at 40k asterix stayed below
  random; consistent with Stream-X needing millions of Atari frames.

### 5. Diagnosis / strategy shift

- Full-res Atari from pixels, batch 1, no replay, at 40k/100k frames is
  extremely hard; this is related to the known "stream barrier".
- Stream-X solves stability, not sample efficiency.
- New plan: shared clean architecture + novel algorithm **ACORN-PS**:
  - shared architecture for all baselines (so algorithm is the variable),
  - Stream-X signal normalization + shared LayerNorm/sparse init/trust bounds,
  - replace random GVF projections with **streaming SPR** predictive loss,
  - **evidence-aware gate** for sparse `W`,
  - **surprise-modulated reopening** at game switches / TD surprise,
  - multi-step/n-step credit (existing n-step ring buffer),
  - evaluate at GMAtari 100k / 400k / eventually 2M frames.

## Current ACORN-PS implementation

`configs/acorn_ps.yaml` shared architecture:

```
[gray, diff] 2x84x84
  -> online input normalization
  -> Conv 2->32 + LayerNorm + LeakyReLU + Pool
  -> Conv 32->64 + LayerNorm + LeakyReLU + Pool
  -> Conv 64->64 + LayerNorm + LeakyReLU + Pool
  -> flat z in R^6400
  -> deterministic k-WTA k=120 -> s
  -> W [6400,256] (ACORN group)
  -> LayerNorm + LeakyReLU
  -> U [256,18] (ACORN group; num_gvf=0)
```

Features in `agent.py`:

- Dynamic `conv_channels`, `hidden_width`, `num_gvf`, `k`, `leaky_relu`,
  `head_activation`; old defaults preserved for T1–T8.
- `evidence_gate`: active-conditioned `act_mu/act_sq/act_n`, shrinkage prior,
  gate uses active evidence; whole-tensor `mu/sq` still decays every step.
- `surprise_reopen`: after `old.eoe3` or large TD surprise, relax gate for
  `surprise_window_decisions`.
- `use_spr`: streaming predictive latent loss through n-step ring buffer
  (`old.inp` dense conv latent + actions -> target projection of current latent,
  momentum target projection). Gradient on conv encoder orthogonalized against
  RL gradient. Not replay; no extra buffer beyond existing n-step ring.
- `use_spr` combined in ACORN and Adam; Stream-Q branch also combines SPR
  gradients into `phi_grads` (implemented).
- `target_network`, `normalize_obs`, `reward_scale`, `sparse_init`,
  `conv_trust_region` reused from earlier code.

Configs added:

- `configs/acorn_ps.yaml`
- `configs/adam_ps.yaml` (same arch, Adam+SPR)
- `configs/streamq_ps.yaml` (same arch, Stream-Q+SPR)

## Verification done after implementation

- `python3 -m pytest -q` -> **11 passed** (`tests/test_acorn.py` 8 + new
  `tests/test_acorn_ps.py` 3).
- `python3 -m py_compile agent.py runner.py experiments/*.py tests/*.py` ->
  `COMPILE_OK`.
- GPU direct smoke tests for all three configs 400 frames:
  - ACORN-PS ~6.8s
  - Adam+SPR ~3.7s
  - Stream-Q+SPR ~4.0s
- Runner/harness smoke with `configs/acorn_ps.yaml` 400 frames:
  exit 0, `FINAL_FPS ... fps=60.8` including startup.

## Currently running / pending experiment

At handoff, a background job is running 3 concurrent **100k-frame**
`asterix` seed-0 pilots through `runner.py`:

- `ps100k_acorn_asterix` with `configs/acorn_ps.yaml`
- `ps100k_adam_asterix` with `configs/adam_ps.yaml`
- `ps100k_streamq_asterix` with `configs/streamq_ps.yaml`

Logs: `/tmp/ps100k_{acorn,adam,streamq}.log`
Output dirs: `atari_benchmark/atari_results/ps100k_*_asterix/0/`

Expected duration ~30–45 min concurrently at ~35–60 fps/process. If session ends
before completion, check `ps` / logs and rerun the command in the runner
section below. Do not overwrite partial result dirs unless intentionally
restarting.

## Next steps after those pilots

1. Analyze 100k block reward/min vs random baseline, finite values, Q/GVF loss,
   Q gradient share, `frac_hot`, `beta` spread, encoder/W movement, SPR head
   updates, `W` active support, and Q vs Monte-Carlo correlation.
2. If any method shows a promising late-block learning trend, replicate with
   3 seeds at 400k frames and include a 3-seed random baseline.
3. Compare ACORN-PS vs Adam+SPR vs Stream-Q+SPR under the **same shared
   architecture**; only claim sample efficiency if ACORN-PS reaches reward
   thresholds in fewer frames, not just stability.
4. After a learning-capable setup exists, rerun the GMAtari reopening sequence
   `asterix -> breakout -> asterix` to test cold→hot reopening.
5. Keep honest reporting: 100k/400k single-game runs are not a 32-game
   GMAtari benchmark score.

## Commands

Run tests:

```bash
cd /workspaces/sheaf-goose
python3 -m pytest -q
```

Run a single config:

```bash
python3 runner.py --game asterix --frames 100000 --seed 0 \
  --optimizer acorn --config configs/acorn_ps.yaml \
  --experiment ps100k_acorn_asterix
```

Run baseline counterparts:

```bash
python3 runner.py --game asterix --frames 100000 --seed 0 \
  --optimizer adam --config configs/adam_ps.yaml \
  --experiment ps100k_adam_asterix

python3 runner.py --game asterix --frames 100000 --seed 0 \
  --optimizer streamq --config configs/streamq_ps.yaml \
  --experiment ps100k_streamq_asterix
```

Run the concurrent batch:

```bash
cd /workspaces/sheaf-goose
rm -rf atari_benchmark/atari_results/ps100k_*
run_one() {
  name=$1; cfg=$2
  (python3 runner.py --game asterix --frames 100000 --seed 0 \
    --optimizer acorn --config "$cfg" \
    --experiment "ps100k_${name}_asterix" \
    > "/tmp/ps100k_${name}.log" 2>&1; \
   echo "ps100k_${name}_DONE rc=$?" >> "/tmp/ps100k_${name}.log") &
}
run_one acorn configs/acorn_ps.yaml
run_one adam configs/adam_ps.yaml
run_one streamq configs/streamq_ps.yaml
wait
```

Git remote/history: the workspace root `.git` had to be re-initialized for
this handoff; intended origin is
`https://github.com/rakidelmoro/sheaf-goose.git` (`main`). The nested
`atari_benchmark/` is the unmodified harness clone; treat as submodule /
external dependency rather than editing it.
