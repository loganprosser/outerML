# NN1 d0 training: why 5 to 7 of 8,000 steps were skipped

1 sigma resolution = (P84.13 - P15.87)/2. Units: cm for positions, um for d0 errors, GeV for pT.

## Cause

- A Cholesky failure in the final Gauss-Newton normal matrix (free mode, NN1 chain only) gives NaN covariance, NaN sigma-head input, NaN loss, so the step is skipped.
- It is not an NN1 blow-up: the offending tracks have NN1 offsets of 0.35 to 1.7 stated sigma (clamp +-3 never reached, 0 saturated offsets).
- Chain of events on the offending tracks (6 events, seed 1 rerun, all with exactly one bad track in the 2048-track batch):
  1. NN1 shifts the hits by under 2 sigma. The Kasa circle seed of the moved hits collapses: seed radius 14.6 to 28.2 cm, against 125 to 4,217 cm for the seed of the unmoved hits.
  2. The two Gauss-Newton steps from that seed diverge: |d| after step 2 = 279 to 2,099 cm in 5 of 6 events (6.6 cm in the 6th).
  3. The final normal matrix is numerically not positive definite (Jacobi-scaled Cholesky info 4 or 5, cond 1e9 to 1e14) and `solve` returns NaN.
- Free mode matters: the same NN1 weights on the same hits in beam mode (beam-line row, 1/(1e-3 cm)^2 on N_dd) end at |d| < 0.5 cm with cond 200 to 3e5 and finite output. Dataset is not the factor: prompt tracks (tr_0) in free mode diverge as well.

## Evidence

Bad tracks (diag/d0_s1.json, diag/repro.json; w_1 training sample, 167,096 tracks after the `ok` cut):

| step | pT [GeV] | eta | stubs | NN1 max offset [sigma] | seed R plain [cm] | seed R after NN1 [cm] | \|d\| after fit [cm] | final N cond | Cholesky info |
|---|---|---|---|---|---|---|---|---|---|
| 2898 | 63.1 | 1.80 | 6 | 0.50 | 125 | 28.2 | 2099 | 7e9 | 5 |
| 3514 | 117.9 | -2.14 | 6 | 0.58 | 2707 | 14.6 | 874 | 6e9 | 5 |
| 3829 | 130.8 | -1.77 | 6 | 1.72 | 588 | 26.1 | 1372 | 8e9 | 5 |
| 4028 | 49.8 | -1.69 | 5 | 0.53 | 2511 | 20.0 | 1274 | 4e9 | 5 |
| 4693 | 125.3 | -1.86 | 6 | 0.51 | 3739 | 15.1 | 279 | 9e11 | 5 |
| 4826 | 29.8 | -2.01 | 4 | 0.35 | 4217 | 15.3 | 6.6 | 1e14 | 4 |

Same 6 tracks in beam mode with the same net state: stage "none" (finite), |d| 3e-4 to 0.46 cm, cond 209 to 2.8e5 (diag/repro.json).

Population (diag/probe.json, 167,096 w_1 training tracks, net in eval mode; 354,973 prompt tr_0 tracks give the same pattern):

| net | fit mode | seed R after NN1 < 100 cm | \|d\| > 3 cm | non-finite |
|---|---|---|---|---|
| d0 seed 1, final | free | 44 | 16 | 0 |
| d0 seed 1, final | beam | 44 | 0 | 0 |
| z0 seed 1 (beam-trained) | free | 76 | 17 | 0 |
| z0 seed 1 (beam-trained) | beam | 76 | 0 | 0 |
| z0 seed 2 (beam-trained) | free | 95 | 40 | 0 |
| z0 seed 2 (beam-trained) | beam | 95 | 0 | 0 |

- The seed collapse occurs in beam mode too (same counts), but the beam row pulls d back, so the fit stays finite. In free mode 0.01 to 0.02 % of tracks (about 20 to 40 of 167k) diverge to |d| > 3 cm and a handful of those, depending on the batch composition, hit a failed Cholesky.
- Non-finite is borderline numerics: 3 of the 6 tracks fail in the batch of 2048 but not alone, and none fails in the whole-set pass (chunks of 8192). The skip counts differ run to run (5 to 7 originally, 6 in my rerun) for the same reason (GPU nondeterminism).
- The three analogue fixes are already in `train_nets.py` / `gf.py`: `ok` cut (plain fit only), +-3 clamp on NN1 offsets, skip of non-finite steps. The gap: `ok` is evaluated on the plain fit, so it cannot see tracks that only break after NN1 moves the hits, and free mode has no beam row to keep the Gauss-Newton step bounded.
- 6 events, 6 tracks: high pT (30 to 131 GeV), 4 to 6 stubs, |eta| 1.7 to 2.1. Too few to say which of these matter; I did not compare against the population frequency of these cells.

## Fix and retrain

`train_nets_fix.py`: `train_nets.py` with `G.solve` replaced by a guard. Tracks whose Jacobi-scaled Cholesky fails get a zero step and a diagonal covariance instead of NaN. Nothing else changes (data, loss, schedule, skip rule, checkpoint rule). 5 d0 seeds retrained, runs in `runs_nn1_fix/` (cluster: .json .npz .pt; local: .json only), `runs_nn1/` untouched.

| quantity | original NN1 (runs_nn1) | solve guard (runs_nn1_fix) |
|---|---|---|
| skipped steps per seed, of 8,000 | 5, 6, 7, 7, 5 | 0, 0, 0, 0, 0 |
| guarded solves per seed (training + all evaluation passes) | n/a | 8, 7, 9, 3, 6 |
| d0 1 sigma resolution, gun17 extended test, all pT, per seed [um] | 128.97, 129.11, 129.10, 128.95, 128.65 | 129.36, 129.01, 130.54, 129.24, 129.27 |
| same, mean of 5 seeds [um] | 128.96 | 129.48 |
| holdout loss (Gaussian NLL) per seed | 0.6613, 0.6607, 0.6631, 0.6629, 0.6611 | 0.6623, 0.6601, 0.6690, 0.6597, 0.6601 |

d0 1 sigma resolution [um] by pT bin, all |eta|, mean over 5 seeds (evaluate_nets.py code, output redirected to diag_eval/):

| model | 2-5 GeV | 5-10 GeV | 10-30 GeV | 30-65 GeV | 65-100 GeV | 100-135 GeV | >= 135 GeV |
|---|---|---|---|---|---|---|---|
| gigafit + Lorentz (no net) | 538.3 | 266.4 | 136.3 | 101.3 | 90.6 | 90.2 | 90.6 |
| NN1, original | 524.2 | 259.0 | 134.0 | 100.6 | 88.5 | 90.6 | 90.0 |
| NN1, solve guard | 525.2 | 258.7 | 134.1 | 100.5 | 88.5 | 91.1 | 90.7 |

Better / tie / worse of d0 cells (28 cells = 7 pT bins x 4 |eta| groups of evaluate_nets.py) against gigafit + Lorentz, per seed:

| | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | mean |
|---|---|---|---|---|---|---|
| original: better/tie/worse | 6/22/0 | 8/20/0 | 7/21/0 | 6/22/0 | 7/21/0 | 6.8/21.2/0.0 |
| solve guard: better/tie/worse | 7/21/0 | 7/21/0 | 5/20/3 | 7/21/0 | 7/21/0 | 6.6/20.8/0.6 |
| 5-seed mean prediction: original | | | | | | 6/22/0 |
| 5-seed mean prediction: solve guard | | | | | | 5/21/2 |

Against improved KF + LUT both versions are 0/0/28 (worse in every cell).

## Does "NN1 alone barely helps on stubs" change?

- No. The guard removes the skips but does not move d0: mean 1 sigma resolution 128.96 um (original) vs 129.48 um (guard), a +0.4 % change within the seed spread (seed 3 alone moves by +1.4 um, other seeds by -0.1 to +0.4 um). The per-bin gain over the plain fit stays 14 um (2.6 %) at 2-5 GeV, 7 um at 5-10 GeV, about 2 um (1 to 2 %) at 10-100 GeV, none above 100 GeV.
- The 5 to 7 skipped batches (of 8,000, one track each out of 2,048) were not hurting the training; the original d0 numbers can be kept. The write-up sentence "the cause was not investigated" can be replaced by the cause above.

## Checked / not checked

- Checked: rerun of seed 1 with per-step instrumentation (6 skips, all loss non-finite, none gradient-only); stage of first non-finite value on every bad track (all at the final covariance); replay of the 6 saved batches with the saved net states (batch, single track, chunked, free vs beam); whole-training-set counts for 3 nets x 2 modes x 2 datasets; 5 retrained seeds; evaluation with the existing code; md5 of existing results_nets_g17.json and cost_gf.json unchanged.
- Not checked: why Kasa collapses to R of 15 to 28 cm on 4 to 6 near-straight stubs (a root-cause fix would be a better seed on the moved hits or a bounded GN step); other targets or cfgs (NN2, NN123) in free mode; the PU200 test set; whether guarded tracks change the test 1 sigma (the guard is not applied in evaluate_nets.py, test non-finite counts equal the original: 21 per seed).
- Seed-to-seed spread of the d0 1 sigma resolution is about 0.5 um (original), so differences below that are not resolved by these runs.

## Files

- stubs/diag_nn1_skips.py (instrumented training), diag_probe.py (population counts), diag_repro.py (replay), train_nets_fix.py (guard), eval_fix.py (evaluation with redirected output)
- stubs/diag/ (d0_s1.json, repro.json, probe.json; cluster also .pt states), stubs/diag_eval/, stubs/runs_nn1_fix/
