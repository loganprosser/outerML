# Complete-review evidence dossier (verified during this review)

All numbers below were re-verified against raw artifacts during this review
(2026-01-14), or computed fresh in the review's own audit scripts. Console-only
claims were re-executed and reproduce.

## The candidate final model (from README parts 1-4)

Heteroscedastic 256/128 MLP, 43,402 params / 43,008 MACs, 35 inputs (6 outer
hit x,y,z,r + mask + FastFit 5-params, rotated to a canonical phi frame,
standardized), 5 mean heads + 5 sigma heads, NLL loss (phi wrapped).
Precision: FP16 (lossless: 12.144 vs 12.153 um RMSE) or weight-only INT12/16
per-channel (12.13/12.15; INT8 weight-only costs 5 um: 17.37; full INT8 PTQ
124.5 / QAT 70.9 um — destroys the correction; inputs reach |x|~134).
Routing (part 3c): c<-XGB, eta<-FastFit passthrough, phi<-gated NN with XGB
fallback, d0<-hybrid A(25x3 XGB on NN leftover) + exclude-gate, dz<-gated NN
with FastFit fallback. Part-4 veto on top: escalate to full tracking if
z-kink flag OR |FastFit d0| > 500 um OR sigma_d0 > 25 um.

## Population facts (review-verified)

- Part-1 sample (filtered_particles.csv, 22,513 muons, |eta|<0.9): true d0
  std 8.90 um in the prompt core (99.996% of tracks, |d0|<100 um); a handful
  of hyper-displaced outliers up to |d0|=1.2 m live in the FULL sample.
  Review correction (verified): the val split (4,502) contains NO track with
  |truth d0| > 1 mm; its truth-d0 std is 8.80 um. The 68.8 um "val std" the
  review first mis-read is the RESIDUAL target's std — dominated by FastFit's
  own errors (max residual 1.325 mm = fit failures, not displacement). The
  NN's r=0.984 on part 1 is residual-vs-residual (its literal training
  target); the published r=0.234 is pred-d0-vs-truth-d0 over the whole val
  split. Implication: the NN predicts FastFit's residual nearly perfectly,
  yet still loses to the zero predictor on d0 RMSE — the residual variance
  is fit-error, not d0-signal.
- Part-2/3 sample (filtered_particles_noEta.csv, 93,359 particles, 60,634
  fittable, |eta|<2.8): same 8.9 um core. Holdout (12,126) true d0 std 8.93 um,
  med |d0| 5.85 um, p99 |true d0| 23.5 um.
- Hits are truth-level simhits (simhit_x/y/z columns), hitType 4, lower
  sensors only, no digitization/smearing anywhere in the repo. The 8-12 um
  headline numbers are fit/ambiguity error with ZERO measurement noise. No
  stub emulation, no multiple-scattering-in-sensor noise.
- Hits/track: 35% of raw muons have <3 hits (0: 27.8k, 1: 4.9k, 2: 2.0k of
  93.4k); fittable set requires >=3.
- No FPGA target documented anywhere (chip, latency budget, resource budget,
  I/O format). Only README line 3: "FPGA-deployable residual NN".

## Null-baseline audit (review-computed, central finding)

On the muon holdout (n=12,126), d0:
- zero predictor RMSE 8.93 um, MAE 7.05 um
- deployed NN RMSE 12.07 um, MAE 6.81 um, r 0.138
- FastFit RMSE 177.6 um, r 0.063
- NN optimal rescale alpha=0.131 -> RMSE 8.85 um (= true_sd*sqrt(1-r^2), exact)
- hybrid A 25x3 ungated 12.06 -> exclude-gated 8.62 um (flag 0.05%, n=6-12
  tracks) [reproduced; README 8.58]
- gated phi with XGB fallback 0.389 mrad [README's 0.39, reproduced]; with
  FastFit fallback 0.425; XGB-700 alone 0.493. Bootstrap CI on
  gated-minus-XGB (2000 resamples): [-0.170, -0.052] mrad, excludes 0.
- dz gated 60.36 mm vs FastFit 63.03 [both in gate_targets.json]
- Per-band: barrel NN 8.48 (r 0.403), transition 14.44 (r 0.058), endcap 9.87
  (r 0.047); zero: 8.78/8.94/9.39.
=> On this population the NN beats zero only on MAE (6.81 vs 7.05) and
per-track correlation (0.138 vs 0); on RMSE the zero predictor wins. The
"gated 8.6 um" equals the trivial floor: the muon sample has ~no d0 dynamic
range. Headline "12 um -> 8.6 um" must be read as "no worse than the floor,
with rare-catastrophe protection", NOT "8.6 um d0 resolution".

## Direct-target trees (review-computed; gap in parts 1-3)

Parts 1-3 only ever trained trees on the FastFit-residual target. The old
project (recovering-d0) trained HistGBM DIRECTLY on truth d0. On the identical
Part-3 split (train 48,508 / val 12,126, same 35 features):

HistGBM(max_depth=6) direct-d0, zero-shot:
- holdout: RMSE 8.33 um, MAE 6.52, r 0.362, p99 22.6, max 39.2
  (vs NN 12.07/6.81/0.138/23.8; zero 8.93/7.05)
- by band: barrel 7.68 (r 0.523), transition 8.71 (r 0.239), endcap 9.33
  (r 0.124) — beats NN and zero in every band; reproduces old project's
  r~0.55 barrel claim (their sample was |eta|<0.9 = barrel).
- new samples clean+prompt (zero-shot): med 5.9/5.8 um, p99 26/64,
  p99.9 81/96, max ~100, r +0.14/+0.03 — i.e. collapses to the population
  prior OOD (better than the NN's med 10.3/12.1, p99 438/1154, r~0; zero med
  6.0/5.8, p99 27/65). Earlier 50 mm p99 in review audit was a unit bug
  (predictions already in um); verified corrected.
- union-trimmed RMSE (worst 1% by any method): HistGBM 7.88 vs NN 8.07 um.
- pred_sd/true_sd: HistGBM 0.36 (shrunken), NN 1.06.
- Not tested: endcap-heavy training, longer training, sigma head, seeds,
  quantization, per-parameter routing for c/eta/dz; XGBoost direct variant.

## Per-parameter information audit (muon holdout, review-computed)

param  true_std  zero_RMSE  NN_RMSE  FF_RMSE  r_NN  r_FF   NN_MAE  zero_MAE
c      79.7e-3   79.7e-3    3.05e-3  2.88e-3  0.999 1.000  0.577e-3 44.4e-3
eta    1.41      1.41       1.69e-3  0.82e-3  1.000 1.000  0.352e-3 1.22
phi    1.81 rad-ish  1.81   9.14e-3  1.12e-3  ~0    ~0     0.319e-3 1.57
d0     8.93 um   8.93      12.07    177.6    0.138 0.063  6.81    7.05
dz     4350 mm   4350      77.7     63.0     1.000 1.000  21.1    3471
(c/eta/phi/dz in their usual units; NOTE: the phi r values printed by the
review audit script were error-truth correlations, not information — phi is
in fact essentially fully determined: trivial-baseline RMSE 1.81 rad vs NN
9.14 mrad / FastFit 1.12 mrad.)
=> c, eta, dz, phi all carry essentially total information — the NN's job
there is a small polish on a well-determined fit (and on phi RMSE FastFit
is better: 1.12 vs 9.14 mrad; the NN wins phi only on MAE, 0.319 vs 0.451
mrad, and on gated RMSE, 0.39 vs 0.49 mrad).
=> d0 is the ONLY information-limited target — and it is the only one where
the NN is worse than the zero predictor on RMSE (12.07 vs 8.93 um) on the
muon holdout, and where per-track recovery is weak (r 0.138).

## Seed instability

- Part 1 (4 seeds): 256/128 spans 12-53 um; 415k production arch spans
  19-272 um. Part 2 (3 seeds): global 256/128 barrel spans 8.5-83.7 um;
  worst-seed overall 56.5 -> 8.8 um after sigma-gating.
- DEPLOYED MODEL SEED AUDIT (review-computed): the deployed checkpoint is
  runs_full/global_hetero_256x128/final.pt (export_for_xgb.py line 68;
  run_full_study.py seed 42). The other two trained seeds of the same arch
  are far worse on the same holdout: seed1337 RMSE 56.5 um r=0.029,
  seed2024 RMSE 67.3 um r=0.014 (runs_full/*/metrics.json; seed-42
  re-verified live: 12.07 um, r=0.138). The deployed champion is the best
  of 3 seeds, selected on the same val split used for all headline
  evaluation. No seed-selection protocol is documented in the README.
  Typical-seed d0 quality is therefore r~0.01-0.03 UNGATED (gating rescues
  RMSE to ~8.8 um per part 2, but not r). Deterministic direct-target trees
  (review HistGBM r=0.362) do not have this problem.
- Sigma-gating rescue is seed-robust (part 2) and transfers to new samples
  (AUC 1.000 on every split, check_assumptions.out), but gate THRESHOLDS
  (25 um, top-0.1%) were tuned on the eval holdout itself (README caveat),
  and only ~12 tracks are flagged at the 0.1% budget.
- Calibration: coverage 49% at 1 sigma / 79% at 2 sigma (under-covers;
  results/calibration.json). Sigma head is rank-useful (Spearman 0.65-0.79
  c/eta/phi/dz; 0.12 for d0 on muons) but not calibrated probability.

## New-sample findings (part 4, all scripts now run)

- check_assumptions.py (never run before this review; now run): gate AUC
  1.000 vs FastFit catastrophes on all splits of both new samples; clean-
  prompt flag rates 1.3%/3.7%, kept med 10.1/11.6 um.
- xgb_newdata_eval.py (never run before; now run): XGB 25x3 transfer: d0 med
  30.1/144.4 um (inherits FastFit tail); hybrid A traces NN (10.3/12.1);
  phi XGB 0.19/1.00 mrad med vs NN 0.15/0.80. Part-3c routing verdicts hold.
- Zero-shot muon-only NN: clean-prompt med 10.3 (pion) / 12.1 (ttbar) vs
  5.4 holdout; -6 um signed bias; endcap weakest (27-36 um med).
- Combined training (4 configs) loses to muon_only EVERYWHERE incl. on the
  new samples themselves; gate flag rates collapse to 0.00-0.27% on
  combined models (sigma calibration breaks); muon_new_clean has late-epoch
  val collapse; runs_combined/config_comparison.json.
- NN erases genuine displacement (|pred|/|truth| ~ 0.01 for |d0 truth| >
  2 mm, r goes NEGATIVE -0.42/-0.50, while FastFit r 0.60/0.75 and med
  371-542 um); sigma only partially aware (46-59%).
- Three-arm veto (z-kink OR |FastFit d0|>500um OR sigma>25um): catches
  99.8/99.9% of NN catastrophes at 2.28% muon cost; kept med 5.4/10.0/10.6;
  escalation 75% below 3 GeV (ttbar) vs 15-20% above 10 GeV.
- z-kink z-only 36.1% ttbar / 7.2% pion; z+phi variant over-flags 74% of
  ttbar (that is where the README's 74% number comes from — clean_split_eval
  used z OR phi; the summary's 36.1% is the z-only flag).

## Reproducibility gaps found

- README 0.39 mrad (phi gated) and 8.58 um (hybrid+exclude-gate) are
  console-only; both reproduce (0.389 / 8.62).
- splice.log in small-NN root references a moved script (stale failure log).
- eval_new.log overflow RuntimeWarning in gate computation (cosmetic).
- hybrid_badseed.log stale ModuleNotFoundError.
- check_assumptions.py and xgb_newdata_eval.py were authored but never run
  before this review (now run; outputs saved).
- Old project's best outer-only d0 result (KF+Kasa+HistGBM-boosted, r=0.600,
  med 4.65 um on 4,502-track val, 22.5k muon sample, |eta|<0.9) was never
  benchmarked against the small-NN champion. Review's direct-HistGBM
  replication on small-NN data reproduces the old r~0.5 barrel number,
  suggesting the old result is real and the NN underperforms it.
- No FPGA target/latency/resource spec anywhere. "FPGA-deployable" is
  asserted, not demonstrated (no HLS, no synth report, no hls4ml, no
  resource estimate beyond param/MAC counts).

## Old project context (../d0-recovery/notebook/recovering-d0/log.md)

- Same muon-gun family (22,512 tracks, |eta|<0.9, pt>1.9 GeV). Null-baseline
  confound was DISCOVERED there (2026-09-02 log entry) — the small-NN parts
  1-3 never mention it. The old project decided to report absolute
  resolution vs cutoff, and pivoted to correlation (r) as the metric.
- Circle fit r vs radius cutoff: 0.413 (all) -> 0.114 (outer-only) ->
  0.000 (<3 hits). Geometric wall at <3 hits confirmed 5 independent ways.
- hist_gbm_boosted (HistGBM DIRECT on d0 with circle-fit params among
  features): r 0.838 (all) / 0.550 (outer-only). Binned-trend plots
  confirmed the trend is real, not shrinkage illusion.
- KF+Kasa+boosted: r 0.970 (all) / 0.600 (outer-only), med 4.65 um. Best
  old result. On the same 4,502-track val split convention.
- Displaced triage classifier: AUC 0.998 outer-only (100 um-2 mm injected).
- Geometric (orthogonal-distance) circle fit and stereo-pair dedup change
  nothing (r 0.114 -> 0.114/0.115) — the wall is missing lever arm, not fit
  quality.

## Part-2/3 result table (for cross-checking)

- FastFit d0: overall RMSE 177.6 um / MAE 72.3; barrel 70.5/25.8,
  transition 183.6/84.6, endcap 338.7/176.7 (baselines.json; dxy in cm).
- NN 256/128: overall 12.07/6.81; barrel 8.48, transition 14.44, endcap 9.87
  (rmse); MAE 5.99/7.21/8.29 (splice.json nn rows).
- XGB 700x5: c 2.04e-3, eta 0.86e-3, phi 0.49 mrad, d0 52.7 um, dz 63.7 mm.
- Hybrid A 25x3: d0 11.9 um ungated (hybridA_d3_t25.json); 8.62 exclude-gated.
- Splice recipe (3b): c 2.04e-3, eta 0.82e-3 (FastFit), phi 0.49 mrad, d0
  11.4 um, dz 63.0 mm.
- Robust (3d, union-trimmed 1%): hybrid vs NN d0 8.08 vs 8.13 (p=1e-3,
  Wilcoxon); c/dz ties; phi 700-tree slightly worse.
- New samples all-tracks RMSE is meter-scale (kinked/displaced dominate);
  compare only within clean+prompt, or medians/p99, never raw RMSE.
