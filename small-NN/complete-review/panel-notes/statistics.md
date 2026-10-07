# Panel: STATISTICAL VALIDITY — small-NN review

Reviewer scope: seed lottery, zero-floor, gate-threshold tuning, part-3d methodology,
calibration, under-powered cells, per-headline verdicts. Everything below was either
read directly from the cited artifact this session or is derived arithmetic from
artifact numbers (labeled "derived").

## What I verified directly (spot-checks)

- Seed spread, global 256/128 (runs_full/global_hetero_256x128{,_seed1337,_seed2024}/metrics.json,
  n_val=12126): seed42 RMSE 12.07 um / MAE 6.81 / r 0.138; seed1337 56.5 / 7.60 / 0.029;
  seed2024 67.3 / 7.88 / 0.014. The deployed checkpoint (final.pt, seed 42) is the best
  of 3 and the other two are 5x worse on RMSE with essentially zero skill (r~0.01-0.03).
- Barrel 256x128 seeds: 8.92/r0.372, 10.29/r0.304, 8.95/r0.363 — stable, as the dossier says.
- Transition: 94.64 um/r0.009 (seed42) vs 15.81/r0.06 (seed1337) — 6x seed swing. Endcap:
  43.44/r0.005 vs 46.72/r0.025 on n=1284 — no seed shows skill.
- results/calibration.json, hetero_256x128: coverage_1sigma 0.492, coverage_2sigma 0.786
  (nominal 0.68/0.95), rmse 12.15 um, predicted_sigma_rms 12.76 um, mse_over_predvar 0.907.
  Coverage claim in the dossier (49%/79%) confirmed exactly.
- xgb_study/results/gate_targets.json, pca_dxy block: spearman_sigma_vs_abserr = 0.118
  (the d0 sigma head is nearly rank-blind in-distribution); and the sigma-gated d0 with
  XGB fallback gets WORSE as the flag budget grows (RMSE 54.6/69.0/77.6/87.9 um at
  0.1/0.5/2/5% flag) — the shipped "exclude-gate" (drop, no fallback) is a different,
  tail-removal mechanism, not a sigma-ranked quality win.
- 66 sweep_*/hybridA_* config JSONs in xgb_study/results — depth x n_estimators grid
  (d2-d8 x t25-t700) all scored on the same 12,126-track holdout used for headline eval.
- README.md lines 211-214 state the project's own caveat: 0.1% thresholds chosen on the
  evaluation holdout; ~12 tracks flagged; endcap n=1284. Lines 218-233 document part 3d.

## Q1. Seed lottery: impact and required protocol

Every d0 headline that used the deployed checkpoint (12.07 um, r 0.138, hybrid-A 8.58,
gated 8.6-8.8, part-3d hybrid gain) is a best-of-3 estimate selected on the evaluation
split itself. The honest central estimate for this architecture is the seed distribution:
{12.07, 56.5, 67.3} um, r {0.138, 0.029, 0.014} — i.e. a TYPICAL seed has no d0 skill.
Selection-on-eval-split biases: (a) the reported RMSE/r optimistically, (b) every
downstream artifact built on seed-42 residuals (hybrid A trains on the seed-42 leftover,
so its 8.58 inherits the selection), and (c) the architecture comparison itself — the
"256/128 beats 415k" table compares best-seed vs best-seed across architectures with
n=3 (part 1: 256/128 spans 12-53 um, 415k spans 19-272 um over 4 seeds; the distributions
overlap heavily at n=3-4).

Required protocol before any deployment or publication claim:
1. >=5 seeds, report median AND worst seed per architecture; deploy only on a
   worst-seed-passes-spec rule (gating rescue to ~8.8 um is seed-robust per part 2, but
   r is not rescued — say so).
2. A tuning/selection split strictly disjoint from the final untouched holdout; the
   current holdout has now been used for seed selection, 66-config XGB sweeps, gate
   thresholds, and part-3d — it is burnt. A fresh sample (or k-fold CV) is mandatory
   for any number that survives into a paper.
3. Pre-registered metric (see Q2) so the seed/threshold/architecture choices cannot be
   made in its shadow.
4. Since a deterministic direct-target HistGBM reaches r=0.362 on the identical split
   (EVIDENCE.md, review-computed), the NN must beat it on the median seed, not the best.

## Q2. Zero-floor: which headlines survive, and the metric to lead with

Population fact: muon holdout true-d0 std 8.93 um, med |d0| 5.85 um, p99 23.5 um — the
target is nearly degenerate. Zero predictor RMSE = 8.93 um. Derived arithmetic that
sharpens the whole story: NN RMSE^2 (145.7 um^2) minus zero RMSE^2 (79.7 um^2) is
66 um^2/track x 12,126 tracks = 8.0e5 um^2 of excess MSE; ONE track with a 1,325 um
error (the documented max residual, a fit failure) contributes 1.76e6 um^2. So the
entire "NN loses to zero on RMSE" gap is carried by roughly one to a dozen tail tracks —
while on typical tracks the NN wins on MAE (6.81 vs 7.05). Both headline framings
("NN beats zero" via MAE/gating, "NN loses to zero" via RMSE) are tail-vs-typical
confusions on a degenerate target.

Headline triage:
- "12.15 um beats 415k (18.9 um)" — RE-FRAME. Two problems: seed selection (typical
  seed is 56-67 um), and 12.15 is worse than the trivial 8.93 floor on the only metric
  it is quoted on. Publishable only as an architecture/param-count table WITH seed
  spread columns and a zero-predictor row.
- "8.6-8.8 um gated / 8.58 um hybrid" — as a d0-resolution claim: RETRACT. It equals
  the trivial floor (zero 8.93 on the full set; zero on the 99.95% kept subset is
  ~8.9 by construction). The 12.06 -> 8.62 jump is the removal of ~6-12 tail tracks,
  not added resolution. Honest re-frame: "with a 0.05% exclude-rate the recipe is
  statistically indistinguishable from the zero predictor on this population; its
  value is catastrophic-tail removal, demonstrated OOD."
- "12 um -> 8.6 um improvement" — RETRACT as an improvement claim; it is "removes the
  tail that made the NN worse than nothing."
- What the study should have led with: per-track recovery r (pred vs truth d0) with a
  seed-spread band, plus a skill score vs the zero predictor
  (1 - RMSE/RMSE_zero, negative for the deployed NN: 1 - 12.07/8.93 = -0.35), plus
  OOD medians/p99 on the new samples. On that ledger: deployed NN r 0.138 (best-of-3),
  HistGBM direct r 0.362 deterministic, old-project KF+Kasa+boosted r 0.600 barrel.
  The old project already discovered the null-baseline confound (2026-09-02 log) and
  pivoted to r; parts 1-3 never mention it.

## Q3. Gate thresholds tuned on the eval holdout

Inflation risk is real and specific: the 25 um sigma threshold and the top-0.1% budget
were chosen on the same 12,126 tracks used for every headline, and only ~12 tracks are
flagged — the gated numbers are computed on a set whose composition the threshold
selection itself fixed. Additionally gate_targets.json shows the flag-budget "sweep"
{0.1, 0.5, 2, 5}% was evaluated on the same holdout, and 66 XGB configs were scored
there too — the multiplicity is large and every selected number sits at the optimistic
edge of it.

Does new-sample AUC=1.0 rehabilitate the concept? Partially, and cleanly so:
- What transfers: the sigma head's RANK ordering against extreme failures. AUC 1.000
  vs FastFit catastrophes on every split of both new samples (check_assumptions.out),
  and the three-arm veto catching 99.8/99.9% of NN catastrophes — that is a rank-based,
  OOD-validated property and does not depend on the holdout-tuned threshold value much
  (catastrophes are far in the tail).
- What does not transfer: the specific 25 um threshold's calibration and the exact
  flag-rate/cost trade-off. Clean-prompt flag rates on new samples are 1.3%/3.7% —
  13-37x the tuned 0.1% budget — so the "0.05% exclude cost" is an in-distribution
  number only. The threshold must be re-fixed on a fresh sample (or reported as a
  cost curve), and the sigma-gated-d0-with-fallback variant should be dropped outright
  (it makes d0 worse at every budget: 54.6-87.9 um).

## Q4. Part-3d methodology (union-trimmed RMSE, Wilcoxon)

Sound. Dropping the union of the worst 1% by any method before comparing paired RMSE
is the right tail-proof construction (it cannot favor either method's tail), and
Wilcoxon signed-rank on paired per-track errors is appropriate for the typical-track
question. This is the most statistically careful part of the project. Two caveats:
- The 8.08 vs 8.13 um (p=1e-3) hybrid-vs-NN d0 gain is ~0.6% on a quantity that sits
  AT the zero floor, was obtained on the burnt holdout, and inherits seed-42 selection
  through the hybrid's training target. Given a typical seed has r~0.01-0.03, this
  gain is not established to exist for the architecture, only for the lucky checkpoint.
- Is 0.5-1% worth a second FPGA model? No, not on this evidence. The hybrid (125
  trees / 927 leaves, hybridA_d3_t25.json) is cheap, but it rides the NN that fails
  the seed test, and the same part-3d framework was never run against the one model
  that actually beats the floor with skill — direct-target HistGBM (union-trimmed 7.88
  vs NN 8.07 per EVIDENCE.md). Run 3d including the direct tree before spending any
  FPGA budget on the hybrid.

## Q5. Calibration under-coverage vs rank-based gate use

calibration.json: 49.2% / 78.6% coverage at 1/2 sigma vs 68/95% nominal. The sigma
head is NOT a calibrated uncertainty — quoting "sigma_d0 > 25 um" as a probabilistic
statement is unsupported. However, the gates only use sigma's RANK: Spearman 0.65-0.79
for c/eta/phi/dz and — critically — 0.118 for d0 in-distribution, with the gate's
power coming entirely from extreme-tail separation (AUC 1.0 OOD). Verdict: rank-based
gate use is statistically legitimate and validated; coverage/probability claims must
be retracted or the sigma head recalibrated (temperature/isotonic on a fresh tuning
split) before any coverage number is quoted. Note also the OOD asymmetry: sigma is
"honest" on displaced tracks (AND-veto fails at 64-70% catch) — i.e. sigma
under-flags exactly the NN's erasure failure, so the veto needs the FastFit-d0 arm,
which the three-arm design correctly includes.

## Q6. Under-powered cells and multiplicity

- Endcap n=1284 (10.6% of holdout): every endcap r (0.005, 0.025) is consistent with
  zero skill; seed spread 43.4-46.7 um RMSE. No per-band endcap claim is supportable
  at this n. Endcap is also the weakest band OOD (27-36 um med). Collect an
  endcap-heavy sample before any endcap statement.
- Transition n=6310: seed spread 15.8-94.6 um — the per-band "transition 14.44" for
  the deployed NN is again best-of-3.
- Multiplicity: ~80 result JSONs in xgb_study/results (66 sweep+hybrid alone) plus
  gate budgets plus seeds, all scored on one 12,126-track holdout. The chance that the
  best config beats its own true expectation by noise alone is high. All selected
  numbers need one fresh-sample confirmation pass.

## Q7. Per-headline verdicts

| Headline | Verdict |
|---|---|
| 256/128 d0 12.07/12.15 um, beats 415k | RE-FRAME (seed-selected; worse than 8.93 zero floor on RMSE; report seed spread + zero row) |
| Gated/hybrid d0 8.58-8.62 um as resolution | RETRACT as resolution; RE-FRAME as "matches trivial floor + removes rare catastrophes" |
| "12 -> 8.6 um improvement" | RETRACT (tail removal, not improvement over floor) |
| NN MAE 6.81 vs zero 7.05 (typical tracks) | PUBLISHABLE (small, honest; state it is the only metric where NN beats zero on d0) |
| Phi gated 0.39 vs XGB 0.49 mrad, bootstrap CI [-0.170,-0.052] | PUBLISHABLE (only headline with a proper CI; transfers OOD: NN 0.15/0.80 vs XGB 0.19/1.00 mrad med) |
| dz gated 60.4 vs FastFit 63.0 mm | PUBLISHABLE but minor (vs 4350 mm std; threshold caveat applies) |
| c<-XGB / eta<-FastFit routing | PUBLISHABLE (r~1.0 targets; part-3d ties are sound) |
| Three-arm veto, 99.8/99.9% catch, AUC 1.0 OOD | PUBLISHABLE — the strongest result; re-fix 25 um threshold on fresh data; report pT-dependent escalation (75% < 3 GeV) |
| Sigma head as calibrated uncertainty (49%/79%) | RETRACT as probability; keep as rank score |
| "NN is the best available d0 corrector" | RETRACT — deterministic direct-target HistGBM r 0.362 > NN 0.138 in every eta band, OOD-safe collapse (med 5.9/5.8 vs NN 10.3/12.1) |
| Barrel-model seed stability (r 0.30-0.37) | PUBLISHABLE |
| Part-3d conclusion (hybrid helps only d0, ~0.5-1%; routing is the answer) | PUBLISHABLE methodology; RE-FRAME the d0 gain (checkpoint-specific; vs wrong competitor) |
| "FPGA-deployable" | Out of panel scope, but no latency/resource evidence exists; do not pair with statistical claims |

## Recommendation

MODIFY. The project contains genuinely publishable, properly-validated assets — the
part-3d paired-trimmed methodology, the phi gating result with a real CI, the OOD
veto with AUC 1.0, and the routing table — but the d0 story as headlined is a
selection-biased tail artifact on a near-degenerate target, and the model-choice
omission (direct-target trees) is disqualifying until closed. Required model/protocol
changes: (1) lead with recovery r + skill-vs-zero across >=5 seeds, median and worst;
(2) benchmark direct-target HistGBM (barrel r 0.523) inside the full routing/veto
recipe — it may replace the NN's d0 head entirely and remove the seed lottery;
(3) burn the current holdout for selection only and re-fix all thresholds on a fresh
sample; (4) recalibrate or demote the sigma head to rank-only; (5) grow the endcap
sample before any per-band endcap claim.
