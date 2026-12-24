# RESULTS

This is ACORN on the GMAtari harness. It is not a GMAtari benchmark score
(which requires 32 games x 400k frames x >= 4 seeds). No replay, no parallel
environments, no evaluation episodes.

Hardware: Quadro RTX 4000 8 GB, CUDA available, PyTorch `2.2.0a0` (devcontainer
image), `ale-py==0.12.1`, NumPy pinned to `1.26.4` because the preinstalled
PyTorch cannot import NumPy 2.x. All ACORN/Adam runs used `device: cuda`
(confirmed in each run's `agent_notes.json`).

## Measured frames/sec (the required first task)

Bundled `agent_random` on `asterix`, 100k emulator frames, harness-default
sticky 0.25 at 60 Hz:

```
python atari_bench.py agent_random --game asterix --cycles 1 \
    --cycle_frames 100000 --instance_dir atari_results/fps_random/0
completed in 0:00:22.764800  ->  100000 / 22.7648 = 4,347 wall fps
```
The harness itself reported ~4,050 frames/s. The bundled `agent_scratch`
(training every 4 frames) ran at ~54 fps and was stopped after 51 s.

Our ACORN agent: ~280 fps single-process synthetic timing; in the actual
concurrent experiment runs the harness reported:
- E-A (3 concurrent seeds): **165–166 fps** each, 120k frames in ~722 s
- E-C (6 concurrent seeds/optimizers): **96 fps** for ACORN, **109 fps** for
  Adam, 100k frames in ~918–1046 s
- E-B/E-D (6 concurrent runs): **87–117 fps**, 100k frames in ~854–1146 s

## E-A — reopening test (asterix -> breakout -> asterix, 40k each, 3 seeds)

Run: `configs/ea.yaml`, `--game asterix,breakout,asterix --frames 40000`,
seeds 0,1,2, ACORN, GPU. Harness switch frames are 39999 and 79999.

Files: `results/ea_plot.png`, `results/ea_summary.csv`,
`results/ea_headline.json` (and per-seed `reopen_events.csv`).

**Headline scalar: fraction of previously-cold synapses that become hot
within 5000 frames of the switch**

| seed | switch 1 (asterix→breakout) | switch 2 (breakout→asterix) |
|---|---|---|
| 0 | 13174 / 427539 = **0.0308** | 18 / 427514 = **0.0000** |
| 1 | 13910 / 427540 = **0.0325** | 150 / 427303 = **0.0004** |
| 2 | 6109 / 427552 = **0.0143** | 115 / 427427 = **0.0003** |
| mean | **0.0259** | **0.0002** |

Observations:
- At the starting hyperparameters (`kappa=1.0`, `lam=1e-2`) the gate is
  nearly permanently closed. On sampled log checkpoints `W_frac_hot` is
  essentially 0 throughout; `W_mean_alpha` stays at `0.001000` and
  `W_mean_abs_w` stays at ~`0.0081` (the N(0,0.01) initial value).
- `U` does move slightly: e.g. seed 0 `U_mean_alpha` grows from `0.001000` to
  `0.001292` around the first switch, and `U_mean_abs_w` goes from `0.0081` to
  ~`0.0119`; it then largely stalls.
- `t_snr` shows only weak support for the two predictions. Around the first
  switch W `t_snr` is ~0.011 before and slowly rises to ~0.0175 over
  2500–5000 frames after, while U `t_snr` falls (~0.085 -> ~0.070). Around the
  second switch U `t_snr` falls (~0.120 -> ~0.079) while W rises from ~0.0046
  to ~0.014. The qualitative "falls then rises" is visible for U, weak for W.
- First-switch cold→hot is 1.4–3.3% (small but nonzero), second-switch is
  0.00–0.04% (background-like). The gate is mostly a permanent amputation at
  these starting values, not a robust reopening mechanism.

## E-B — learnable support (one game, 100k frames, 1 seed)

Run: `configs/eb.yaml`, `--game asterix --frames 100000 --seed 0`.
Files: `results/eb_plot.png`, `results/eb_summary.csv`.

- `W_frac_hot` is **0.00000** at every sampled checkpoint (0, 25k, 50k, 75k,
  100k).
- `U_frac_hot` is episodic and tiny: 0.00488 at ~25k frames, 0.00000 at 50k,
  75k, 100k.
- conv `frac_hot` ~0.
- Support is therefore essentially empty for `W` and near-empty for `U` at
  `kappa=1.0`.

## E-C — ACORN vs Adam (asterix, 100k frames, 3 seeds each)

Run: `configs/ec.yaml`, Adam lr `6e-4`, betas `(0.9, 0.999)`, identical
architecture/targets/epsilon schedule.
Files: `results/ec_curve.png`, `results/ec_curve.csv` (cumulative reward per
minute vs frames, mean ± range across seeds).

**Final cumulative reward per minute (60 Hz frames, 100k-frame window)**

| optimizer | mean | range (min..max) | seeds |
|---|---|---|---|
| ACORN | **713.05** | 560.84 .. 803.37 | 3 |
| Adam | **561.47** | 519.16 .. 629.05 | 3 |

Per-10k-frame reward-per-minute blocks (mean over 3 seeds):

| frames | ACORN | Adam |
|---|---|---|
| 0–10k | 960 | 894 |
| 20–30k | 870 | 774 |
| 40–50k | 690 | 414 |
| 60–70k | 624 | 360 |
| 80–90k | 636 | 468 |
| 90–100k | 618 | 432 |

**Honest verdict: ACORN >= Adam numerically on this comparison, but this is
not evidence that ACORN learned a useful policy.**
- Both agents' reward rates fall relative to early exploration; neither shows
  a learning curve that improves with experience.
- ACORN's `W` stays effectively frozen (`W_frac_hot` mean ~0–5e-6, `W` weights
  unchanged); `U` moves slightly in 2/3 seeds (e.g. seed 0 `U_mean_abs_w`
  0.0081 -> 0.0117; seed 1 ~0.0078 unchanged; seed 2 0.0100). ACORN's reward
  is essentially random-policy/episode behavior more than a learned policy.
- Adam's Q-values blow up (`qmax` tens -> hundreds) and its loss oscillates;
  its performance degrades more than ACORN's. The ACORN advantage here is
  mostly **not diverging**, not learning more.
- Starting values `kappa=1.0`, `lam=0.01` leave the gate almost closed under
  sparse k-WTA, so ACORN has not had a fair demonstration at these settings;
  the spec's sweeps (`kappa` in {0.5,1,2}, `lam` in {1e-3,1e-2,1e-1},
  `eta_theta` in {0.01,0.03,0.1}, `zeta` in {0,1e-5,1e-4}, `k` in
  {30,60,120}) have not yet been run beyond the E-D flags.

## E-D — ablations (asterix, 100k frames, 1 seed each)

Run: `configs/ed*.yaml`. Files under
`atari_benchmark/atari_results/ed*_acorn_asterix/0/log.csv`.

| ablation | reward/min | W_hot mean | U_hot mean | final W_alpha | final U_alpha | final W_abs_w | final U_abs_w | note |
|---|---|---|---|---|---|---|---|---|
| ed1 no gate | 496.8 | 0.99988 | 0.99988 | NaN | NaN | NaN | NaN | **diverged to NaN at frame 1880**; conv1 |w| 0.058 -> 27 -> 3.6e4 -> 3.1e14 -> NaN |
| ed2 no meta (beta fixed) | 775.8 | 0.00000 | 0.00230 | 0.001000 | 0.001000 | 0.00809 | 0.00932 | finite; still W frozen |
| ed3 no zeta (zeta=0) | 739.8 | 0.00000 | 0.00092 | 0.001000 | 0.001292 | 0.00809 | 0.01149 | finite; similar to default |
| ed4 conv Adam, ACORN heads | 531.0 | 0.00000 | 0.00043 | 0.001000 | 0.001000 | 0.00809 | 0.00807 | Adam on conv stem made things worse here |
| ed5 no conv stem | 489.6 | 0.00000 | 0.05829 | 0.001000 | 0.001755 | 0.00799 | 0.01016 | constant encoder; no visual policy |

Notes:
- E-D(1): without the gate the conv stem has no overshoot bound (spec allows
  skipping it for conv) and the full dense gradient updates drive an
  explosion/NaN; the gate is clearly not decoration, but this ablation
  diverges rather than giving a clean low-performance comparison.
- E-D(5): with no conv stem the encoder is a constant zero vector, so k-WTA is
  constant and the policy has no visual information; reward is the lowest in
  the table, consistent with the conv stem being required.

## E-E — theta fragility on weight flipping (CPU, not Atari)

Run: `python experiments/e_e_fragility.py`.
Correct Degris et al. setup: 20 Gaussian inputs, first 15 target weights 0,
last 5 target weights ±1 (scaled by target scale), one of the 5 flipped every
20 samples with probability 0.5. ACORN/Autostep normaliser
`theta = eta_theta / sqrt(sq)`, `use_gate=False`, `zeta=0`, alpha0=1e-3,
metadecent on.
File: `results/ee_fragility.csv`.

- Best `eta_theta` at target scale 1: **0.2154**
- Best `eta_theta` at target scale 10: **0.02154**
- Ratio: **10.00** — exactly one order of magnitude for a 10x target-scale
  change, not *less than* one order. The normaliser bounds the sensitivity
  (the unnormalised IDBD meta-step is expected to shift much faster with
  target scale), but at these settings the best meta-step still scales as
  1/target_scale.

## Step 0/1 diagnostics and pilots (after the initial E-A/E-C runs)

Step 0 added diagnostic-only logging (`configs/diag.yaml`,
`experiments/diag_report.py`) and ran ACORN and Adam for 40k frames on
`asterix` seed 0, plus a harness random baseline (`agent_random`, 100k frames,
916.2 reward/min; 10k-frame blocks 990..846).

Key diagnostic findings (`results/diag_summary.md`):
- ACORN `W_hot = 0` on every decision and `W` weights did not move; conv did
  not move; `U` moved slightly then stalled.
- `W` support is heavy-tailed, not homogeneous: at frame 35k only 45.9% of
  rows had ever been selected; `p_i` quantiles q50/q90/q99/max =
  0/0.0356/0.358/0.957.
- Active-only `W` `t_snr` is still low: mean ~0.10, p90 ~0.18; active
  fraction >= kappa=1.0 averages 0.00041 (max 0.033). Gate closure is not only
  zero-gradient sparsity.
- GVF side heads dominate ACORN gradients: median Q loss 2.4e-5 vs GVF loss
  sum 0.250; median Q gradient norm on W 0.0061 vs GVF 0.712; GVF > Q on
  95.8% of W steps and 96.4% of U steps. G9..G11 random projections dominate
  median GVF loss.
- ACORN meta-level barely moves: U beta changed for only ~2.7% of entries;
  alpha stays ~0.001..0.00129; W beta essentially unchanged.
- Adam is not numerically diverging: Q settles around raw reward scale
  (median ~186); it learns values but its policy reward drops as epsilon
  anneals (1062 -> 828 -> 648 -> 342 reward/min); random is ~916/min.

Step 1/2 pilot results (`configs/pilot_*.yaml`, 40k frames, seed 0,
`results/pilot_summary.md`):
- `kappa=0.5` does not explode, but only a tiny fraction of W is hot
  (mean 0.026%, max 0.68%); W weights essentially unchanged; Q gradient share
  remains ~4%; no reward improvement (last block 720 vs random ~936).
- `kappa <= 0.2` opens W/U/conv support and starts beta/weight movement, but
  **conv1 explodes** (0.00757 -> 1.55e12 at kappa=0.2; up to ~1e16 at lower
  kappa) and diagnostics become non-finite shortly after (first NaN decisions
  between frames ~1884 and ~9880). Runs after the explosion are not valid
  learning evidence.
- Head-balance pre-explosion check at `kappa=0.1`: lowering `lambda_gvf`
  from 0.2 to 0.02 to 0.002 shifts Q gradient share from ~38% to ~78% to
  ~98%, and increases beta/weight movement substantially (W beta changed up
  to 60%, U beta changed ~94%), confirming GVF dominance is real and
  tunable. Conv still explodes before learning can be assessed.

### Conv trust-region follow-up pilot (`configs/pilot_tr_*.yaml`)

The follow-up batch enabled a conv safety bound (gradient clip 10, trust
region eta=0.05, weight clamp +/-1.0) and reran 40k-frame pilots:
`results/pilot_tr_summary.md`.

- Conv is now finite and bounded: conv1 `mean|w|` ended at 0.018, 0.069,
  0.140, 0.026, 0.080 across the five runs (previous no-trust runs reached
  1e12..1e17). No post-update NaNs occurred.
- Gate and head balance both worked mechanically:
  - W hot fraction became nonzero: 0.27% (kappa .2), 2.5% (kappa .1),
    6.1% (kappa .05), 1.9% (lambda_gvf .02), 2.0% (lambda_gvf .002).
  - Q gradient share on W rose from ~4% baseline to 24% at kappa .2, and
    92-99.8% under kappa .1 / lower lambda_gvf.
  - `beta` movement became large (W beta changed 45-51%, U beta 97-100% in
    the aggressive runs), and alpha quantiles separated widely.
- But a new stability problem appeared: U/Q values and loss run away in the
  aggressive runs:
  - U `mean|w|` reached 1.01 (kappa .1), 115609 (kappa .05), 10.5
    (lambda_gvf .002); q_max reached 193150 in kappa .05 and loss 1.36e15.
  - alpha hits both bounds (p10 ~1e-7, p90 ~0.1) and beta std is 2.2-4.5.
  - Reward still degraded: last-block reward/min 540 (kappa .2), 432
    (kappa .1), 522 (kappa .05), 612 (lambda_gvf .02), 522
    (lambda_gvf .002), all below the ~936 random baseline for that block.
- The more moderate trust-region run (`lambda_gvf=0.02`, kappa .1) stayed
  numerically saner (q_max 51.6, weight ~0.29) but still did not improve
  reward.

**Blocking next requirement:** stabilize the Q/U bootstrapping dynamics
(e.g. target network / reward clipping / Huber loss / value or U trust
region) before interpreting any learning curves. Full pilot table is in
`results/pilot_tr_summary.md`; earlier diagnostics are in
`results/diag_summary.md` and `results/pilot_summary.md`.

### Stabilization pilot (`configs/pilot_stab_*.yaml`, 40k frames, seed 0)

Base: kappa=0.1, lambda_gvf=0.02, conv trust region on. One stabilizer per
run; summary in `results/pilot_stab_summary.md`.

- **reward_clip=1.0**: stable and tiny, but over-suppressed learning:
  q_max ~0.13, U |w| ~0.0099, Q gradient share ~8-10%, last block 558
  reward/min (below random).
- **huber_delta=1.0**: stable but also over-suppressed: q_max ~0.053, U |w|
  ~0.0085, Q share ~9-10%, last block 702 reward/min.
- **alpha_max=0.01**: still unstable values: U |w| 0.555, q_max spike 6213,
  last block 504 reward/min.
- **target_network (hard sync every 1000 decisions)**: the only run that
  stayed both sane and active:
  - conv1 bounded (~0.009), U |w| 0.191, q_max settled ~22 (max 70.9),
    no post-update NaNs.
  - Q gradient share 85-99.9%; beta moved strongly (W beta changed 72%, U
    99.9%), alpha not saturated.
  - reward/min blocks: 900, 792, 900, **1080**; random 10k-block baseline
    is mean 916 +/- 42 (max 990 over 10 blocks).
  - 1-seed result only; needs multi-seed verification.

No stabilizer besides target network prevented both Q/U runaway and
over-suppression; target network is the first configuration with a plausible
late-block reward increase above random, but E-A/E-C conclusions still
require 3-seed validation.

### Target-network 3-seed validation (`results/target_validation.md`)

40k-frame target-network pilots on `asterix` for ACORN and Adam, 3 seeds
each, plus 3-seed random harness baselines (100k frames each):

- ACORN last-block reward/min: 1080, 612, 756 (mean 816, range 612-1080);
  blocks per seed: 0: 900/792/900/1080, 1: 990/666/702/612,
  2: 792/720/666/756.
- Adam last-block reward/min: 594, 522, 648 (mean 588).
- Random 3-seed all 10k-frame blocks: mean 889.8, std 103.7, min 594, max
  1080. The earlier ACORN seed-0 1080 block is inside random variation
  (random seed 1 had a 1080 first block); ACORN target-network mean last
  block 816 is below random mean ~890.
- All target-network runs stayed numerically healthy after warmup (no
  non-finite diagnostics; ACORN qmax median 11-15, max 71-82; U |w| 0.14-0.21;
  conv1 |w| < 0.01; Adam U |w| 0.04-0.05, conv1 < 0.09).

Conclusion: target network stabilizes Q learning and keeps the heads active,
but does **not** yet improve policy reward over random in 40k frames, and
the single-seed 1080 signal did not replicate. Adam + target network also
does not improve reward and is lower than ACORN's last-block mean. Next
diagnostic should distinguish bad value estimates from exploration/annealing
effects (value vs Monte-Carlo/n-step returns, action selection quality, and a
longer 100k target-network run) before further optimizer tuning.

### Value-quality and fixed-epsilon diagnostic (`results/value_diagnostics.md`)

Ran 40k-frame ACORN + target-network pilots with fixed low epsilon (0.05,
greedy from start) and fixed moderate epsilon (0.5), 3 seeds each, plus
Q/Monte-Carlo diagnostics on the existing annealed target runs:

- Fixed eps 0.05 last-block reward/min: 540, 432, 810 (mean 594); blocks
  per seed: 0: 486/738/702/540, 1: 432/306/486/432, 2: 378/576/432/810.
- Fixed eps 0.5 last-block reward/min: 864, 846, 810 (mean 840); blocks
  per seed: 0: 774/702/810/864, 1: 684/792/756/846, 2: 738/882/972/810.
- Annealed (0.05 at end of 40k) last mean 816.
- Q values do fit the n-step/bootstrap target somewhat: corr(q_max,target)
  0.45-0.73 across fixed-eps runs; but corr(q_chosen, logged Monte-Carlo
  trajectory return) is weak (-0.06..0.24). Median delta_q is slightly
  negative (Q > target) in all runs.
- The policy clearly pays for greedy exploitation: 95% greedy behavior
  (fixed eps 0.05) gets mean last block 594 vs 840 at ~50% greedy (fixed eps
  0.5); both are still below random all-block mean 889.8.

Interpretation: Q fits its bootstrapped targets but does not yet predict
realized returns well enough to select good actions; exploration at 0.5 only
gets closer to random because it acts random more often.

### 100k target-network ACORN run (`results/value_diagnostics.md`)

Completed 3 seeds at 100k frames (`target100k_acorn_asterix`):

- Blocks per seed (10k frames each):
  - seed 0: 900, 792, 900, 1080, 720, 792, 918, 630, 612, 846 (last 846)
  - seed 1: 990, 666, 702, 612, 666, 684, 666, 720, 540, 576 (last 576)
  - seed 2: 792, 720, 666, 756, 810, 846, 774, 396, 540, 522 (last 522)
- Last-block mean **648**, below the 40k target last-block mean 816 and
  below random all-block mean 889.8.
- Q max median 12.5-17.4, max 74-171; U |w| 0.58-0.90; conv1 <0.01;
  no non-finite diagnostics after warmup.
- Q target correlation 0.56-0.64; Q vs MC trajectory return correlation
  0.07-0.16.

Longer training does not close the value-to-policy gap: Q still tracks its
bootstrapped target somewhat but remains weakly related to realized returns
and the greedy policy degrades reward further.

### GVF-off and conv-Adam diagnostic (`results/value_diagnostics.md`)

40k-frame, 3-seed pilots on `asterix`, both with target network and
`kappa=0.1`:

- **lambda_gvf=0** last-block reward/min: 774, 594, 666 (mean 678);
  blocks per seed: 0: 900/756/738/774, 1: 864/972/828/594,
  2: 828/702/630/666. Q target corr 0.54-0.66, Q vs MC corr 0.01-0.09.
  Removing GVF does not improve policy reward; if anything the value/return
  correlation is weaker.
- **conv_optimizer=adam** last-block reward/min: 918, 846, 918 (mean 894);
  blocks per seed: 0: 900/954/738/918, 1: 792/792/594/846,
  2: 702/774/612/918. Q target corr 0.39-0.47, Q vs MC corr 0.01-0.20.
  This is closer to random mean (889.8) but not clearly above it;
  Q target correlation is lower than ACORN-on-conv.
- Q action margins are nonzero but small in absolute terms: median top-1
  minus top-2 margin 0.45-0.89, q_std 1.1-1.9.

Neither removing GVF nor using Adam on conv makes policy reward clearly
better than random; the value-to-policy gap persists.

### Breakout diagnostic (`target_breakout_acorn_breakout`)

3 seeds, 40k frames, ACORN + target network on `breakout`; random baseline
3 seeds x 100k frames is mean 6.41 +/- 1.38 reward/min (range 4-9).

- ACORN 10k-frame blocks:
  - seed 0: 8, 8, 10, 10 (last 10)
  - seed 1: 7, 8, 7, 5 (last 5)
  - seed 2: 8, 9, 9, 10 (last 10)
- Last-block mean 8.3 vs random 6.4, but **this is not learning**: U |w|
  barely changed (0.00808 -> 0.0079-0.0086), W barely changed
  (0.00809 -> 0.00810-0.00829), Q values stayed ~0.02-0.08, and Q vs MC
  correlation was -0.15..0.07.
- Instead each seed locked onto a fixed initial argmax action: the last 10k
  decisions were dominated by action 11 (seed 0), action 1 (seed 1), and
  action 16 (seed 2); ~2,086-2,109 of 2,500 last-block decisions used that
  single action. The apparent reward gain is a fixed-action/initial-Q bias
  artifact, not ACORN learning.

Breakout does not rescue the claim: because the breakout reward scale is
small, ACORN updates are negligible, so the agent falls back to a fixed
initial action. The failure mode is consistent across games: <strong>the
value/policy is not learning a useful action-selection rule</strong>.

### Stream-X baseline (same tiny architecture, 40k asterix)

Implemented Stream-X/Stream-Q ingredients (`configs/streamq_baseline.yaml`:
online observation normalization, reward scaling via discounted-reward-trace
variance, per-sample LayerNorm, ERK sparse init, eligibility trace +
leaky-max StreamingOptimizer, 1-step target, no GVF, no replay). Ran 3 seeds
at 40k frames:

- Reward blocks: seed 0: 504/414/450/396; seed 1: 468/360/306/342;
  seed 2: 198/306/324/324 (last-block mean 354 vs random 890+/-104).
- Q values fit targets well (q_max/target corr 0.81-0.97) but Q vs MC
  correlation remained ~0 (-0.19..0.01); greedy fraction ~0.97.
- U weights ended ~0.012; Stream-Q updates are very small at this scale.
- This is consistent with the Stream-X paper's budgets (Pong 500k agent
  steps; Atari 12.5M-200M frames): 40k emulator frames is far too short to
  expect policy learning. It is an implementation/trajectory sanity check,
  not a fair test of ACORN or Stream-X.

## Falsification checklist

- **E-A shows no reopening?** Mostly yes at the start values: second switch
  reopens 0.00–0.04% (background-like), first switch reopens 1.4–3.3%. The
  gate is near-permanently closed; the design is at best weakly alive here,
  and a hyperparameter sweep of `kappa`/`lam` is required before declaring it
  dead.
- **E-C ACORN ~= Adam within seed noise?** Numerically ACORN is higher
  (713 vs 561 reward/min) with partly overlapping ranges; but both fail to
  improve over early exploration. ACORN is not simply Adam with bookkeeping
  here; it is "Adam with extra bookkeeping that barely moves" plus a much
  more stable (frozen) policy.
- **E-D(1) removing the gate makes no difference?** No difference is false —
  it causes a catastrophic NaN divergence of the conv stem. The gate is
  essential; note the conv overshoot bound was skipped per spec, so part of
  the explosion is ungated conv updates.
- **E-D(5) removing the conv stem gives random performance?** Yes, lowest
  reward (489.6/min) with a constant encoder and no visual policy; no
  convolution, no policy, so no score claim is meaningful.

## Not yet done

- Full prescribed hyperparameter sweeps (`kappa`, `lambda`, `eta_theta`,
  `zeta`, `k`) for E-A/E-C. Current results use the spec's start values
  (`alpha0=1e-3`, `eta_theta=0.03`, `lam=1e-2`, `kappa=1.0`, `zeta=1e-5`,
  `k=60`).
- No GMAtari leaderboard claim is made (single game or 3-game sequences only;
  32 games x 400k x >=4 seeds required for a benchmark score).
