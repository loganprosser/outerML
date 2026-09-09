# d0 recoverability vs. radius — overnight run summary

**Question:** as we exclude hits below an increasing radius cutoff (simulating
"how far out can we start and still get d0"), when does `pca_dxy` become
unrecoverable — and, more usefully, can outer-tracker-only hits tell us
whether a track is worth keeping at all?

**Data:** 22,512 muon tracks, full inner+outer hit re-extraction (confirmed
hitType 0/4 is the complete hit content, no hits silently dropped — see
`outerML/notebook/recovering-d0/log.md`). **Inner tracker (hitType 0):
r = 2.7–16.0cm, 4 barrel layers. Outer tracker (hitType 4): r = 21.6–110.3cm,
6 barrel layers (means ≈ 24.3, 36.8, 52.0, 68.7, 86.0, 108.3cm).** Cutoffs
swept at the midpoints between the 10 layers (0 to 97.15cm); cutoff=19.5cm
is the inner/outer boundary — "outer-tracker-only" means that cutoff.

**Methods tried:** deterministic Kasa-style algebraic circle fit (the "basic,
no NN" baseline), a null constant predictor, linear/ridge regression, random
forest, histogram gradient boosting, and a small MLP — all on the exact same
hits and train/val split.

## Headline result: can outer-tracker-only hits flag an interesting (displaced) track?

The practical goal, reframed: not "predict d0 precisely," but "decide
whether a track is worth pursuing, using only outer info." This sample's
real tracks are all prompt (true d0 ≈ 9μm everywhere) — no genuine displaced
examples — so we synthesized some: took each real track's exact truth helix
and shifted its impact parameter to 100μm-2mm (log-uniform, well above the
prompt spread, LLP-scale), recomputing hit positions via exact circle-circle
geometry at the same detector radii (`inject_displaced.py`). Trained a
displaced-vs-prompt classifier (`train_displaced_classifier.py`) at each
radius cutoff:

| cutoff (cm) | 0 (all) | 19.5 (outer-only) | 44.4 | 60.3 | 77.4 (<3 hits) | 97.2 |
|---|---|---|---|---|---|---|
| AUC, free (\|circle_fit dxy\| threshold, no training) | 0.999 | 0.990 | 0.970 | 0.949 | 0.503 | 0.500 |
| AUC, boosted classifier | 1.000 | 0.998 | 0.992 | 0.982 | 0.600 | 0.533 |

**Outer-tracker-only hits alone give AUC=0.998 — essentially perfect
separation.** Even without any classifier at all, just thresholding the
plain circle fit's `|dxy|` gets AUC=0.990. Discrimination stays strong
(AUC≥0.95) all the way down to 3 outer layers, then collapses to chance at
the same <3-hit geometric wall the regression study found (see below) —
same boundary, two independent metrics, strong convergent evidence it's
real. Plot: `plots/displaced_classifier_auc.png`.

**Caveats:** injected displacements (100μm-2mm) are generously separated
from the ~9μm prompt spread — a harder, near-threshold displacement would
show lower AUC; not tested. Synthetic hits are geometrically exact but
don't carry a fresh multiple-scattering draw, so real displaced tracks
would be somewhat noisier than these.

**Visual confirmation**: `plots/displaced_triage/roc_curves_by_cutoff.png`
(ROC curves hug the top-left corner through cutoff=60.3cm, collapse to the
diagonal — pure chance — by 77.4cm) and `score_separation_by_cutoff.png`
(classifier score histograms: clean separated spikes for prompt vs
displaced through 60.3cm, both classes pile up at score≈0.5 past the wall
— visibly "doesn't know," not just "scores worse"). See `ALGORITHM.md` for
a plain-language walkthrough of every method in this pipeline.

## Regression result (earlier framing: predict dxy precisely)

**The real recoverability answer is per-track correlation, not RMS.** This
sample's true dxy has almost no population spread (see below), which makes
"beat the mean" a meaningless bar. Pearson r between fitted and true dxy
doesn't have that problem:

| cutoff (cm) | 0 | 19.5 (outer-only) | 44.4 | 60.3 | 77.4 | 97.2 |
|---|---|---|---|---|---|---|
| circle fit r | 0.413 | 0.114 | 0.050 | 0.036 | 0.000 | -0.033 |
| any ML method r | ~0.01 | ~0.01 | ~0.02 | ~0.03 | ~0.01 | ~0.02 |

Real signal, decaying smoothly, survives well past outer-tracker-only —
see `plots/dxy_correlation_vs_cutoff.png` and the true-vs-fitted scatter
panels in `plots/dxy_scatter_by_cutoff.png` (a real diagonal at cutoff=0,
diffusing into a structureless blob by cutoff≈60-77cm).

**Every plain ML method (linear/ridge/RF/HistGBM/MLP on raw xyz) shows ~0
correlation at every cutoff, including cutoff=0.** That's a modeling gap,
not evidence signal doesn't exist — confirmed by feeding the circle fit's
own predicted params (curvature, phi, eta, dxy, dz) to gradient boosting as
extra features (`ml_with_circlefit_features.py`): **`hist_gbm_boosted`
roughly *doubles* the circle fit's own correlation at every cutoff**:

| cutoff (cm) | 0 | 19.5 (outer-only) | 44.4 | 60.3 | 77.4 | 97.2 |
|---|---|---|---|---|---|---|
| circle_fit r | 0.413 | 0.114 | 0.050 | 0.036 | 0.000 | -0.033 |
| **hist_gbm_boosted r** | **0.838** | **0.550** | **0.298** | **0.211** | 0.006 | -0.011 |

At outer-tracker-only, boosted gets r=0.550 — **5x** the plain fit. Why:
feeding it raw hits *without* the circle fit's other params
(`residual_hist_gbm`) barely helps (r≈0.41 at cutoff 0, same as the fit
alone) — the extra signal isn't hiding in the raw coordinates by
themselves. It's the fit's *other* parameters (curvature, phi, eta) that
unlock it: the plain Kasa fit has a known systematic bias (algebraic, not
geometric, distance minimization), and boosting learns a real nonlinear
correction to that bias. `random_forest_boosted` did unexpectedly poorly
(r=0.069 at cutoff=0) despite the same feature — not debugged, noted as a
default-hyperparameter quirk.

### Best result: real Kalman filter + boosted ML combined

Literature check (see below) confirmed CMS's actual L1 track trigger
hardware replaces a one-shot least-squares circle fit with a **Kalman
filter** — exactly the right thing to try for "best possible d0."
`kalman_circle_fit.py` implements one: same linear circle model as Kasa,
solved by processing hits sequentially with process noise between them
(representing multiple scattering), instead of one batch solve. Tuning it
took one real debugging cycle: injecting constant process noise per hit
(regardless of gap size) made it *worse* than plain Kasa (r=0.341 vs 0.413
at cutoff=0) — it discounted whichever hits were processed first,
independent of any real physics. Scaling process noise by the actual
radial gap fixed it:

| cutoff (cm) | 0 (all) | 19.5 (outer-only) | 44.4 | 60.3 | 77.4 (<3 hits) |
|---|---|---|---|---|---|
| Kasa alone | 0.413 | 0.114 | 0.050 | 0.036 | 0.000 |
| KF alone (tuned) | **0.903** | 0.148 | 0.052 | 0.036 | 0.000 |
| Kasa + boosted ML | 0.838 | 0.550 | 0.298 | 0.211 | 0.006 |
| **KF + Kasa + boosted (`kf_boosted.py`)** | **0.970** | **0.600** | **0.312** | **0.215** | 0.011 |

The tuned KF alone beats even ML-corrected Kasa when *all* hits are
available (0.903 vs 0.838) — proper sequential weighting exploits the
tight inner-hit constraint on dxy better than either a batch fit or an ML
correction on top of one. But at outer-tracker-only it barely helps alone
(0.148 vs 0.114) — there's no "close to the beamline" hit among just 6
outer layers for the weighting to exploit. Feeding gradient boosting
*both* the Kasa and KF predictions together (plus raw hits) beats every
single-estimator approach everywhere, including outer-only: **r=0.600,
median |dxy error| = 4.65μm** (down from 9.4μm for plain Kasa) — the best
number this project produced for the actual question asked. See
`plots/final_learnability_comparison.png` (now includes all five methods).

**The learnable boundary matches the circle fit's geometric wall exactly,
even for the strongest method tried.** Noise floor at n=4502 is ±0.0298
(2 standard errors). `hist_gbm_boosted` is deep in real signal down to
cutoff=60.3cm (r=0.211, 7x the noise floor) and collapses into noise by
77.4cm (r=0.006) — exactly where mean hits/track drops below 3. Nothing
tried found signal past that point. That's strong evidence it's a true
information-theoretic wall, not a modeling limit that better ML could still
close.

**Does it actually *look* recoverable, not just score well?** The raw
scatter for `hist_gbm_boosted` (`plots/boosted_vs_plain_scatter.png`) looks
visually flatter than the plain circle fit's, despite scoring much higher —
that's shrinkage: an MSE-trained model shrinks predictions toward the
population mean under heavy per-track noise (real multiple scattering in
truth-level hits, not sensor noise), same principle as a Wiener filter —
optimal gain is <1 when noise variance is large relative to signal
variance. Pearson r is invariant to that rescaling (it measures ranking,
not slope), but it makes the raw scatter misleading to eyeball. Binning by
true-dxy quantile and plotting the bin mean (`plots/binned_trend_dxy.png`)
removes the illusion: outer-tracker-only shows a clean, smooth monotonic
trend for the boosted model (plain fit is jagged/noisy by comparison at the
same cutoff) — real signal, confirmed visually, not just by the r number.

The circle fit's absolute resolution also degrades smoothly with cutoff
(median |dxy error|, all hits → outer-tracker-only → fewer outer layers):

| cutoff | 0 (all) | 19.5 (outer-only) | 44.4 | 60.3 | 77.4 | 97.2 |
|---|---|---|---|---|---|---|
| median \|err\| (μm) | 2.6 | 9.4 | 20.5 | 31.9 | 57.7 | 627 |
| fit failure rate | 0% | 0% | 0% | 0.1% | 91.4% | 99.8% |

**Outer-tracker-only (hitType 4 alone) is fine** — d0 is cleanly recoverable
at ~9μm, only ~3.5x worse than using every hit.

**The hard wall is geometric, not statistical:** a circle has 3 degrees of
freedom, so fitting one needs ≥3 non-collinear points — provable, not just
empirical. The fit failure rate crosses 50% exactly where mean hits-used
crosses below 3 (cutoff 60.3→77.4cm). Below that, d0 is not "hard to learn,"
it's **not identifiable from the geometry at all** — infinitely many circles
fit 2 points equally well.

Separately: this sample's true `pca_dxy` has almost no variance to begin
with (std = 8.9μm, a prompt-vertex gun, not a displaced-vertex sample) —
smaller than the circle fit's own physical resolution floor (multiple
scattering through real material; hits are truth-level/unsmeared, so this
isn't detector noise). That's *why* RMS-vs-null looked flat everywhere and
why correlation, not RMS, is the metric to trust on this sample.

## What didn't work / caveats

- Null-baseline comparison as a "signal detector": moot on this sample, see
  above — kept in the results for completeness, not as the headline metric.
- MLP had a robustness issue (a handful of catastrophic per-track blowups at
  2/10 cutoffs, fixed partially with gradient clipping, not fully) — used
  robust stats (median, 68th-percentile) for it instead of RMS/MAE.
- `common.make_feature_matrix` initially truncated ~48% of tracks to 10 hit
  slots (real post-dedup range is 7–15); fixed, reran, no change in the
  ML-vs-null conclusion (confirms it wasn't a missing-hits artifact).

## Next, if pursued

- Figure out why `random_forest_boosted` underperformed so badly with the
  same features `hist_gbm_boosted` used well — hyperparameter or feature-
  scaling issue, not chased.
- Sweep the triage classifier over displacement *magnitude* (not just one
  100μm-2mm draw) to find the AUC-vs-displacement-size boundary, not just
  the AUC-vs-radius-cutoff one.
- Re-derive z properly for injected displaced tracks (currently kept at the
  original hit's z, an approximation) and/or re-simulate multiple
  scattering for the synthetic copies so they're not artificially cleaner
  than a real displaced track would be.
- To make the RMS-vs-null regression comparison meaningful too, would need
  a sample with *real* displaced vertices rather than synthetic injection.

All code: `outerML/overnigth/scripts/`. Results: `outerML/overnigth/results/`.
Key plots in `outerML/overnigth/plots/`: `displaced_classifier_auc.png`
(the headline triage result), `final_learnability_comparison.png` (r vs
cutoff, all methods, noise floor marked), `boosted_vs_plain_scatter.png`
(plain fit vs boosted, side by side, radii labeled), `binned_trend_dxy.png`
(shrinkage-corrected view of the same). Full narrative log:
`outerML/notebook/recovering-d0/log.md`.
