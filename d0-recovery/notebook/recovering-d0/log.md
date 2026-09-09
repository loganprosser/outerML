# recovering-d0

Running log for this project. Keep entries short.

## 2026-09-01 — old-project (SimToRecoDL)

Context from the prior repo, carried over before starting fresh here.

- Source data: CMSSW Phase-2 `trackingNtuple` ROOT files (10-muon gun samples),
  e.g. `trackingNtuple_10mu_pt_0p5_50.root`. Lived at `/data2/segmentlinking/...`
  on a remote CMS tracktrigger machine — not present on this machine, and not
  in this repo.
- Selection: muons only, `|eta| < 0.9`, `pt > 1.9`, `q != 0`.
- Hits: `hitType == 4` = Outer Tracker silicon (lower sensors only), `hitType == 0`
  = inner/pixel. `rootToCSV_multiHitTypes.py` pulled both into one wide CSV per
  track, one row per attached hit type slot.
- Targets predicted: `pca_c`, `pca_eta`, `pca_phi`, `pca_dxy` (d0), `pca_dz`.
- Derived CSVs got staged on NFS (`/nfs/cms/tracktrigger/logan/...`) and read
  from there by the training scripts (`helpers_data.py`).
- No raw ROOT file survives locally — only the filtered/flattened CSVs.

## 2026-09-01 — start

- New repo, fresh start. Goal: recover `d0` (`pca_dxy`) specifically.
- TBD: what's different this time / first experiment.

## 2026-09-02 — full-hit re-extraction

**Problem:** old CSVs only ever requested `hitType` 0/4 and the wide CSV
dedupes to one hit per layer (drops ~19k hits) — couldn't trust it was the
full picture.

**Approach:** wrote `outerML/scripts/extract_full_hits.py`, ran it on the
box with `/data2/segmentlinking/...` directly against the raw ntuple, no
hitType filter, no per-layer dedup, long format (one row per hit).

**Expected:** confirm hitType 0/4 really is everything, or find hit types we
were missing.

**Actual:** 394,511 hit rows, 22,512 tracks. `hitType` values seen: 0
(89,602), 4 (304,389), -1 (520, a tiny ntuple artifact — hit index with no
valid hitType tag, same subdet/r pattern as real hits). So hitType 0/4 *is*
the complete picture for these muon tracks — no hidden hit types. Confirmed
10 clean radial barrel layers: inner (pixel) at r≈3.1/6.2/10.5/14.7cm, outer
(OT) at r≈24.3/36.8/52.0/68.7/86.0/108.3cm. Outer layers are stereo stacks
(upper+lower sensor per layer); inner layers are single-hit.

**Gap:** ~11% of tracks miss ≥1 inner pixel layer (acceptance gaps); outer
coverage is 100%. Not fixed, just noted — the sweep tolerates it (uses
whatever hits a track actually has at each cutoff).

## 2026-09-02 — layer binning: radius, not detector layer index

Decided **not** to sweep on the ntuple's `simhit_layer` index. It restarts
at 1 per subdet (inner layer 1 ≠ outer layer 1) and isn't perfectly clean
(one inner "layer 1" hit measured at r=16cm, mean 3.1cm — looks like an
endcap disk hit mistagged). Switched to a pure **radius cutoff**: keep hits
with `r >= cutoff`, cutoffs computed at runtime as midpoints between the
10 observed radial clusters (`overnigth/scripts/prepare_dataset.py` →
`overnigth/data/radius_cutoffs.json`). Dedup outer stereo pairs down to one
hit per layer (prefer `is_lower==1`) so a layer isn't double-weighted.

Cutoffs (cm): 0, 4.62, 8.34, 12.60, **19.50** (this is the "outer-tracker-only"
point — drops all inner hits), 30.56, 44.39, 60.34, 77.35, 97.15.

## 2026-09-02 — baseline: deterministic circle fit vs radius cutoff

**Problem:** need a no-ML reference curve before judging any learned method.

**Approach:** `overnigth/scripts/baseline_circle_fit.py` — Kasa-style
algebraic circle fit in xy + linear fit of z vs arc length, ported from
`SimToRecoDL/train_fastfit_residual_auto.py:fit_helix_xyz_pca_linearized`,
generalized to a variable hit count. Needs ≥3 non-collinear points. Run on
the fixed validation split (4,502 tracks) at every cutoff.

**Expected:** resolution degrades smoothly as cutoff increases, then hits a
hard wall once <3 layers remain (can't solve a circle from 2 points).

**Actual:** exactly that shape.

| cutoff (cm) | layers kept | fit failed | dxy median\|err\| (cm) | dxy RMS (cm) |
|---|---|---|---|---|
| 0.00  | all 10 | 0.0% | 0.00026 | 0.00188 |
| 19.50 | outer-only (6) | 0.0% | 0.00094 | 0.00653 |
| 30.56 | outer, drop L1 (5) | 0.0% | 0.00135 | 0.00955 |
| 44.39 | outer, drop L1-2 (4) | 0.0% | 0.00205 | 0.01426 |
| 60.34 | outer, drop L1-3 (3) | 0.1% | 0.00319 | 0.02175 |
| 77.35 | outer, drop L1-4 (2) | 91.4% | — | — |
| 97.15 | outermost only (1) | 99.8% | — | — |

**Takeaway so far:** outer-tracker-only (hitType 4 alone, cutoff=19.5) is
*not* a problem for a plain circle fit — d0 resolution is ~65μm RMS, only
~3.5x worse than using every hit (~19μm RMS). The real wall for this
deterministic method is geometric, not statistical: it needs ≥3 surviving
layers, so it breaks hard between cutoff 60.34 (3 layers, still works,
though degraded) and 77.35 (2 layers, fails 91% of the time — few residual
successes are tracks with an extra overlap hit). Open question for the ML
sweep: can a learned method beat the circle fit's floor by exploiting info
a plain 3-point circle can't (e.g. do 2 hits + population priors still carry
signal, or is that just regression-to-the-mean)?

## 2026-09-02 — **important snag**: this sample's true d0 is ~0, null baseline wins everywhere

**Problem noticed while building the null/ML comparison:** true `pca_dxy` in
this whole muon-gun sample has mean=0.0000cm, std=**0.00089cm (8.9 microns)**,
range ±37 microns. That's the *entire* population's spread — this is a
prompt-vertex gun, not a displaced-vertex sample, so every track's true d0
is already essentially zero by construction.

**Consequence:** "predict the training-set mean (~0)" gets RMS=0.000893cm
— beating the circle fit at *every* cutoff, including cutoff=0 with all 10
layers (fit RMS=0.00188cm, 2.1x worse than just guessing zero). Linear,
ridge, random forest, hist-GBM all converge to ~null performance at every
cutoff too (checked: 0.000893–0.000911cm across the board, no cutoff
dependence). This is **not** evidence that outer-only hits lose d0 signal —
it's an artifact of comparing against a target with almost no true variance
to begin with. The circle fit's own noise floor (dominated by multiple
scattering through tracker material at these hit radii, since simhits are
truth positions with no detector smearing) is coarser than the sample's
intrinsic d0 spread, so "beat the mean" is a bar nothing can clear here,
independent of cutoff.

**Gap / decision needed:** the *raw achieved resolution* curve (previous
entry's table) is still real and still degrades cleanly with cutoff — that
part of the story holds. But "resolution vs. null-baseline" is not a useful
metric on this dataset. Paused ML/MLP sweep and no-signal analysis to get
direction on which framing to report before burning more compute repeating
the same non-finding at every cutoff.

**Decision (user):** report absolute dxy resolution (microns) vs cutoff as
the primary metric. Call it unrecoverable once the fit geometrically fails
(<3 surviving hits) and/or resolution degrades past some multiple of the
full-detector number — not via null-baseline comparison.

## 2026-09-02 — bug: ML feature vector was silently truncating hits

**Problem:** user asked how binning works and whether we're "using
everything." Checking closed a real gap: `common.make_feature_matrix` packed
hits into `MAX_SLOTS=10` (naive "4 inner + 6 outer = 10" assumption). Real
post-dedup hit counts range 7–15/track — **10,890/22,512 tracks (48%) have
>10 real hits** (module-overlap hits in the same layer, not stereo
duplicates — genuine extra measurements). So every ML method (not the
circle fit, which already used all hits directly) was silently dropping up
to 5 real hits per track for the best-covered tracks.

**Fix:** bumped `MAX_SLOTS` to 16 (covers observed max of 15) and added a
hard check in `make_feature_matrix` that raises if any track would still be
truncated, so this can't silently regress again. Reran the ML sweep — dxy
numbers unchanged (still ~8.9-9.0 microns RMS at every cutoff, matching
null). Confirms the earlier finding wasn't from missing hits: it's that this
sample's true dxy spread (8.9 microns) is genuinely too small for any of
these regressors to beat guessing the mean, with or without every hit.

## 2026-09-02 — MLP robustness snag

**Problem:** small torch MLP (`mlp_sweep.py`) gave insane dxy RMS (1900-5000
instead of ~0.0009) at 2 of 10 cutoffs, while its own median stayed normal —
a handful of catastrophic per-track output blowups (unregularized ReLU net,
no output clipping), not a real finding.

**Fix attempted:** added gradient clipping (`clip_grad_norm_`, max_norm=1.0)
— reduced the blowup magnitude (38010→1906, 16290→5014) but didn't eliminate
it. Didn't chase further: this is a "try everything" secondary method, not
the main event, and median/p68 (robust stats) are unaffected and sane at
every cutoff. Reported MLP resolution using median/p68 instead of RMS/MAE;
flagged as a known limitation rather than debugged to completion.

## 2026-09-02 — conclusion: the wall is geometric, not learned

Consolidated everything (`consolidate_and_plot.py` →
`results/combined_dxy_resolution.csv`, `plots/dxy_resolution_vs_cutoff.png`).

**Formal argument, not just empirical:** a circle has 3 degrees of freedom
(center x, center y, radius). Fewer than 3 non-collinear point measurements
leave it algebraically underdetermined — a whole family of circles fits
exactly, not a unique one. This is a fact about the geometry, independent
of any fitting method, ML or otherwise. It predicts the fit should become
impossible once mean hits-used drops below 3.

**Empirical match:** circle-fit failure rate is 0% through cutoff=60.34cm
(mean hits used 3.13) and jumps to 91.4% at cutoff=77.35cm (mean hits used
2.09) — crosses 50% exactly where the point count crosses below 3, as
predicted. Where it still runs (≥3 hits), median |dxy error| degrades
smoothly: 2.6μm (all hits) → 9.4μm (outer-tracker-only, hitType 4 alone) →
20.5μm (drop 2 more outer layers) → 31.9μm (3 layers, right at the edge).

**Bottom line:** outer-tracker-only is *not* a problem (9.4μm, only 3.5x
worse than full detector). The real unrecoverable point is a hard geometric
wall at <3 surviving layers, not a gradual statistical fade — and no ML
method did better than the circle fit or the null baseline anywhere, though
that null comparison is confounded by this sample's near-zero true d0 (see
above). Wrote `outerML/overnigth/REPORT.md` as the concise final writeup.

## 2026-09-02 — correlation analysis (the metric the null-comparison couldn't give us)

**Problem:** RMS-vs-null is confounded by this sample's tiny true dxy
spread — need a "is it recoverable" test that doesn't care how narrow the
population is. Per-track Pearson correlation between predicted and true
dxy does: it only asks whether the fit tracks the *right* track's value.

**Approach:** saved raw val-set predictions from every method/cutoff
(`*_predictions.npz`), computed `corr(y_pred, y_true)` per method per
cutoff, plus true-vs-fitted scatter plots for the circle fit
(`correlation_analysis.py`).

**Result — circle fit has real, smoothly-decaying signal:**

| cutoff (cm) | 0 | 4.6 | 8.3 | 12.6 | 19.5 (outer-only) | 30.6 | 44.4 | 60.3 | 77.4 | 97.2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Pearson r | 0.413 | 0.312 | 0.235 | 0.172 | 0.114 | 0.074 | 0.050 | 0.036 | 0.000 | -0.033 |

Scatter plots show it visually: a real diagonal trend at cutoff=0, smoothly
diffusing into a round, structureless blob by cutoff≈60-77cm — matching
r→0 right where mean hits-used drops below 3. **This is the actual
recoverability curve** — cleaner and more honest than the resolution table,
since it isn't confounded by the population's own spread. Signal survives
outer-tracker-only (r=0.114) and fades gradually until the geometric wall,
it doesn't fall off a cliff.

**Important twist — every ML method (linear/ridge/RF/HistGBM/MLP) shows
essentially r≈0 at EVERY cutoff, including cutoff=0 with all 10 layers**,
where the circle fit gets r=0.413 from the *same hits*. This means the
earlier "ML matches null" result wasn't proof that no signal exists past
some radius — it's that these off-the-shelf regressors, given raw hit (x,y,z)
coordinates and no geometric feature engineering, never learned the
curvature-fitting relationship at all, even where it demonstrably exists.
Likely cause: the target's tiny scale/variance next to how easy it is for
MSE-based training to just settle near the mean, combined with the mapping
being a nontrivial algebraic (not linear, not simply tree-splittable)
function of raw coordinates. **Conclusion changes from "no method beats
null" to "our default ML setup failed to learn a relationship the circle
fit proves exists" — a modeling gap, not a signal-absence finding.**

**Gap / open question:** would engineered features (e.g. per-hit curvature
proxies, pairwise hit differences, or just feeding the models the circle
fit's own intermediate quantities) let ML close the gap to the circle fit,
or even beat it? Not attempted yet.

## 2026-09-02/03 — closing the gap: feed the circle fit's own params as ML features

**Approach:** `ml_with_circlefit_features.py`. Two things tried, using the
circle fit's own predicted (pca_c, eta, phi, dxy, dz) as extra inputs
(refit on train tracks too, not just val, so ML gets it for training rows):
1. "boosted" — raw hit features + circle-fit's 5 predicted params, full
   5-target regression (ridge / random forest / hist-GBM).
2. "residual" — predict (true − circle_fit) from raw hit features *only*
   (no circle-fit params given), single target (dxy).

**Expected:** boosted should at least match circle-fit correlation (can
trivially copy the feature); residual tests if raw hits alone carry signal
beyond what the circle fit already extracts.

**Actual — big result, `hist_gbm_boosted` roughly doubles the circle fit's
correlation across the board:**

| cutoff (cm) | 0 | 19.5 (outer-only) | 44.4 | 60.3 | 77.4 | 97.2 |
|---|---|---|---|---|---|---|
| circle_fit r | 0.413 | 0.114 | 0.050 | 0.036 | 0.000 | -0.033 |
| hist_gbm_boosted r | **0.838** | **0.550** | **0.298** | **0.211** | 0.006 | -0.011 |
| residual_hist_gbm r | 0.412 | 0.115 | 0.049 | 0.035 | 0.005 | -0.033 |
| ridge_boosted r | 0.411 | 0.103 | 0.053 | 0.009 | 0.009 | -0.008 |
| random_forest_boosted r | 0.069 | 0.053 | 0.043 | 0.047 | 0.028 | 0.013 |

At outer-tracker-only (cutoff=19.5), boosted HistGBM gets r=0.550 — **5x**
the plain circle fit's 0.114. Mechanistically: `residual_hist_gbm` (raw
hits only, no circle-fit params) barely moves the needle over circle_fit
alone — the extra signal isn't hiding in the raw xyz coordinates by
themselves. `hist_gbm_boosted` (which also gets the circle fit's *other*
predicted params — curvature, phi, eta — as features, not just its dxy
estimate) jumps hugely. Reading: the plain Kasa algebraic circle fit has a
known systematic bias (it minimizes algebraic, not geometric, distance);
gradient boosting is learning a nonlinear correction to that bias using the
correlation between the fit's other parameters and its dxy error — a real,
substantial signal the simple fit leaves on the table.

`random_forest_boosted` is oddly bad (r=0.069 at cutoff=0, worse than
ridge) despite having the same circle-fit feature available — didn't debug
further, noting as an unexplained quirk of default RF hyperparameters
diluting one useful feature among ~90 mostly-redundant ones. HistGBM's
default handling clearly does much better here.

**Where it stops being learnable — matches the circle fit's own wall
exactly:** noise floor at n=4502 is ±0.0298 (2 standard errors). Every
method's correlation is deep in noise by cutoff=77.35cm (hist_gbm_boosted
r=0.006, residual r=0.005) — right where mean hits-used drops below 3.
Even the strongest method tried found *nothing* to exploit there. That's
strong evidence this is a true information-theoretic wall (a circle's 3
degrees of freedom, not enough constraints below 3 points), not a
modeling limitation — no amount of feature engineering pushed past it.

**Conclusion:** d0 is learnable (well above noise) everywhere down to
cutoff≈60cm (3 outer layers, r=0.211 boosted), including outer-tracker-only
(r=0.550 boosted, much better than the 0.114 plain fit implied). It becomes
statistically indistinguishable from noise between cutoff 60.3 and 77.4cm —
exactly where surviving hits drop below 3 per track. Final plot:
`outerML/overnigth/plots/final_learnability_comparison.png`.

## 2026-09-03 — user pushback: which r goes with what, and does it *look* recoverable

**Problem:** user was reading the plain circle-fit numbers (r=0.114 outer-
only) against the boosted-ML claim, and the scatter plots so far only ever
showed the plain circle fit — never the boosted model — so visually
nothing backed up the "5x better" claim. Also asked for explicit detector
radius on the plots instead of just an abstract cutoff number.

**Fixes:**
- Explicit radius, everywhere: inner tracker r=2.7-16.0cm (4 layers), outer
  tracker r=21.6-110.3cm (6 layers) — stamped on
  `plots/boosted_vs_plain_scatter.png` and referenced in this log/report.
- Built real scatter panels for `hist_gbm_boosted`, not just the plain fit
  (`plot_boosted_scatter.py`) — side by side with the plain fit at the same
  cutoffs.

**New problem found immediately:** the boosted model's raw scatter panel
looks *flatter* than the plain fit's, even though its Pearson r is much
higher. That's shrinkage, not fake correlation — a regularized MSE-trained
model shrinks predictions toward the population mean under heavy per-track
noise (real multiple scattering here, not sensor noise), same principle as
a Wiener filter / James-Stein estimator: optimal gain < 1 when noise
variance is large relative to signal variance. Pearson r doesn't care about
the slope, only the ranking — so this doesn't invalidate the r values, but
it makes the raw scatter visually misleading.

**Fix:** `plot_binned_trend.py` — bin true dxy into 12 quantiles, plot the
*bin mean* predicted dxy per bin with SEM error bars. This removes the
shrinkage illusion: individual points don't have to hug the diagonal for
the *aggregate* trend to be real. Result (`plots/binned_trend_dxy.png`,
after fixing a shared-y-axis bug that let one noisy small-n bin flatten
every other panel):
- cutoff=0: both circle fit and boosted ML show a clean monotonic trend
  close to the ideal slope=1 line.
- cutoff=19.5 (outer-only): boosted ML shows a clean, smooth monotonic
  trend (-3.2 to +3.1μm predicted as true goes -17 to +17μm) — plain circle
  fit is jagged/noisy by comparison. This is the visual confirmation that
  outer-tracker-only is genuinely recoverable, not just a favorable-looking
  correlation number.
- cutoff=44.4: still a real but smaller monotonic trend for boosted ML.
- cutoff=60.3: nearly flat, small trend remains (matches r=0.21, weak but
  still 7x the noise floor).
- cutoff=77.4: flat/noisy for both — matches r≈0, the geometric wall.

**Answering "can we improve further":** yes in principle — going from
r=0.114 (plain fit) to r=0.550 (boosted, same hits, same cutoff) already
proves the naive method wasn't extracting everything available. Haven't
established whether 0.550/0.838 is close to the true ceiling (set by real
multiple-scattering noise in truth-level hits, which no method can remove)
or whether more feature engineering / tuning could push it further —
open question, not resolved this session.

## 2026-09-03 — reframing: triage, not regression

**Problem:** user reframed the actual goal — not "predict d0 precisely,"
but "decide whether a track is interesting enough to keep, using outer
info." Asked what "interesting" means; user picked **displaced vs prompt**
(large true |d0| = worth pursuing, e.g. long-lived-particle-like decay,
vs. prompt = discard). This sample's real d0 is ~9μm everywhere — no
genuine displaced examples exist to learn from.

**Approach:** `inject_displaced.py` — synthesize displaced tracks by
inverting each real track's exact truth helix (radius/center from
pca_c/pca_phi/pca_dxy), shifting the impact parameter to a log-uniform
100μm-2mm displacement (clearly above the ~9μm prompt spread, a plausible
LLP-like scale), and recomputing hit (x,y) via circle-circle intersection
at each real hit's *same radius* (exact geometry for a pure helix). z kept
at the original hit's z — a `ponytail:`-flagged simplification (doesn't
re-derive the small z shift from the new PCA arclength origin, and doesn't
re-simulate multiple scattering for the synthetic copy, so synthetic hits
are geometrically cleaner than a real displaced track's would be).

**Sanity check:** hit radii match the real track exactly (as designed, only
angular position shifts); 0/22,512 tracks dropped (shifted circle always
still reached every original layer, expected since displacements are tiny
vs detector radii); injected |dxy| range confirmed 100.0-1999.3μm.

**Expected:** train/val split reused from the regression study, with each
displaced track pinned to the same split side as its prompt original
(avoid leaking near-identical twins across train/val). Two things compared
per cutoff: (1) free baseline — just threshold `|circle_fit predicted dxy|`,
ROC-AUC of that alone; (2) boosted classifier — HistGradientBoostingClassifier
with the same raw-hits + circle-fit-params feature trick that worked for
regression. Expect both to track the same wall as the regression study
(collapse to AUC≈0.5 once mean hits/track drops below 3), and expect the
boosted classifier to beat the free baseline the way boosted regression
beat the plain fit.

**Actual — much stronger than the regression story alone suggested:**

| cutoff (cm) | 0 | 19.5 (outer-only) | 44.4 | 60.3 | 77.4 (<3 hits) | 97.2 |
|---|---|---|---|---|---|---|
| AUC, free baseline | 0.999 | 0.990 | 0.970 | 0.949 | 0.503 | 0.500 |
| AUC, boosted classifier | 1.000 | 0.998 | 0.992 | 0.982 | 0.600 | 0.533 |

**Outer-tracker-only alone gives AUC=0.998 — near-perfect separation.**
Even the "free" baseline (just thresholding the plain circle fit's own
|dxy| — no classifier training at all) gets AUC=0.990 there. Makes sense in
hindsight: classification of two well-separated populations is an easier
bar than precise per-track regression — a moderate correlation (r≈0.55,
from the regression study at the same cutoff) is already more than enough
to cleanly separate "≥100μm displaced" from "~9μm prompt," since the
injected displacement is 10-200x the intrinsic prompt spread.

**Same wall as the regression study, once again:** AUC collapses hard at
cutoff=77.35cm (<3 hits/track) — free baseline drops to 0.503 (pure
chance), boosted retains a small edge (0.600) that fades further to 0.533
at cutoff=97.15cm (1 hit/track) — plausibly the classifier picking up a
faint residual tell (e.g. a single hit's position shifts measurably for
the most extreme ~2mm displacements even without a determinable circle),
but nowhere near useful. This wall keeps showing up identically across
regression and classification, at the same <3-point geometric boundary —
strong convergent evidence it's the real limit, not a quirk of one metric.

**Bottom line for the actual ask (keep-or-discard triage):** outer-tracker-
only hits are enough to flag displaced tracks essentially perfectly
(AUC≈0.99-0.998) down to needing only 3 outer layers present
(AUC≈0.95-0.98). Plot: `plots/displaced_classifier_auc.png`.

**Caveats to keep in mind:** (1) injected displacements (100μm-2mm) are a
generous, well-separated range — a harder/more realistic near-threshold
displacement (e.g. tens of microns) would show a lower AUC and a different
collapse point; not tested. (2) synthetic hits are geometrically exact but
don't carry a fresh multiple-scattering realization (see injection
caveats above) — real displaced tracks would be somewhat noisier than
these. (3) one displacement-scale draw only; didn't sweep how AUC depends
on displacement magnitude itself.

## 2026-09-03 — triage diagnostics: ROC curves + score histograms

**Problem:** only had one plot for the classifier (AUC vs cutoff) — asked
to give it the same visual richness the regression side got, in its own
subfolder, plus a plain-language writeup of the whole pipeline.

**Approach:** re-ran `train_displaced_classifier.py` (added score saving
this time — wasn't persisted originally) into
`results/displaced_classifier_scores.npz`, then `plot_triage_diagnostics.py`
→ `plots/displaced_triage/`: ROC curves (free vs boosted, per cutoff) and
score-separation histograms (P(displaced) for true prompt vs true displaced
tracks, per cutoff). Wrote `ALGORITHM.md` — plain-language walkthrough of
every step in the pipeline (circle fit math, why plain ML failed, the
boosted-feature fix, the displacement injection geometry, the classifier).

**Actual:** confirms everything visually, no surprises. ROC curves hug the
top-left corner through cutoff=60.3cm, collapse to the diagonal (pure
chance) by 77.4cm. Score histograms are the more striking view: clean
separated spikes (prompt at ~0, displaced at ~1) through 60.3cm, then both
classes collapse into an overlapping pile at score≈0.5 at 77.4/97.2cm —
visibly "the classifier doesn't know," not just "scores worse."

## 2026-09-03/04 — literature check: this is a known, actively-developed CMS problem

**Problem:** user asked to drop the classifier framing and go back to
recovering actual track parameters from outer-only hits — then asked
whether anyone else has already solved "outer-tracker-only track finding,"
suspecting circle fit is the right family of tool.

**Research findings (web search, CMS public notes/proceedings):**
- The real CMS Phase-2 **L1 Track Trigger** is built around exactly this
  problem: reconstruct track parameters using *only* outer-tracker stubs
  (no pixel/inner info available at L1 timing budgets). Production
  algorithm: **tracklet seed** (simple analytic estimate from a pair of
  adjacent stubs) → **projection** (extrapolate the seed to other layers,
  look for matching hits) → **Kalman filter** (combines all matched stubs
  into a final best-fit track: pT, eta, phi, z0). Source: Yates et al.,
  "A CMS Level-1 Track Finder for the HL-LHC" (arXiv:2110.02826).
- Our circle-fit approach is the right *family* of tool (algebraic circle
  fit ≈ a simplified, non-recursive stand-in for what CMS does with a
  Kalman filter). A real Kalman filter explicitly models per-layer
  measurement uncertainty and multiple-scattering process noise, which is
  likely why we needed ML correction on top of our simpler Kasa fit to
  close the gap (KF is closer to statistically optimal for this exact
  noise model).
- **Directly on point**: CMS has active R&D specifically on *displaced*
  track finding using outer-tracker-only stubs for long-lived-particle
  triggers — "Displaced Vertex Track Trigger for the CMS Phase-2 Upgrade"
  and CMS-PAS-FTR-18-018 ("First level track jet trigger for displaced
  jets at High Luminosity LHC"). Same idea as our injected-displacement
  classifier, but at a much larger physical scale (impact parameters of
  **a few centimeters**, driven by long-lived-particle decay lengths) —
  our 100μm-2mm test was actually a *harder* regime than their real target,
  so cm-scale displacements would separate even more easily than what we
  measured.
- They require **≥4 or ≥5 stubs** (not the bare mathematical minimum of 3)
  for a reconstructed track in their efficiency studies — consistent with
  our finding that 3 is the hard floor, with real analyses building in
  margin above it rather than running right at the edge.

**Takeaway:** this isn't a novel question — it's the literal design basis
of CMS's real trigger hardware, currently being built for HL-LHC
(commissioning ~2025-2027). Our simplified circle-fit + ML-correction
pipeline reproduces the right qualitative picture; a real next step to
match production quality would be implementing an actual Kalman filter
fit instead of (or alongside) the algebraic Kasa fit.

## 2026-09-07 — building a real Kalman filter (`kalman_circle_fit.py`)

**Problem:** user wants the actual best-effort dxy recovery from outer-only
hits, informed by the literature check above — try a real sequential
Kalman filter instead of the one-shot Kasa least-squares fit, since that's
what the production hardware algorithm does and dxy is specifically the
parameter most sensitive to how per-hit uncertainty gets weighted.

**Approach:** same linear circle model as Kasa (`-(x²+y²) = a·x + b·y + c`),
but solved by processing hits sequentially (ascending radius) with a
standard Kalman update, injecting process noise between hits to represent
multiple scattering (the true circle isn't perfectly static layer-to-layer).
No material-budget map available, so process noise strength (`q_scale`) is
a single tuned hyperparameter (`ponytail:` flagged — real version would use
the Highland formula with per-layer radiation length).

**First attempt failed in a diagnosable way:** injecting a constant amount
of process noise *per hit* (regardless of radial gap) made the KF perform
*worse* than plain Kasa at full detector info (r=0.341 vs 0.413) — because
it discounts whichever hits were processed earliest (inner hits, since we
go ascending-radius) purely due to processing order, not any real physics.
That's backwards: inner hits should anchor dxy tightly, not get forgotten.

**Fix:** scale process noise by the actual radial gap since the previous
hit (`q_scale * Δr`) — more distance traveled = more accumulated
scattering, a hit right next to the previous one shouldn't inject fresh
uncertainty. Re-tuned `q_scale` (log-grid search, 2000 train tracks,
outer-only cutoff) → best ≈3.16e-6.

**Result — a genuinely different picture depending on cutoff:**

| cutoff (cm) | 0 (all) | 19.5 (outer-only) | 44.4 | 60.3 |
|---|---|---|---|---|
| Kasa alone | r=0.413 | r=0.114 | r=0.050 | r=0.036 |
| **KF alone (tuned)** | **r=0.903** | r=0.148 | r=0.052 | r=0.036 |
| Kasa + boosted ML | r=0.838 | **r=0.550** | r=0.298 | r=0.211 |

**With all hits, the tuned KF alone (r=0.903) beats even the ML-corrected
Kasa fit (r=0.838)** — a properly-weighted sequential filter uses the tight
inner-hit constraint on dxy far better than either a naive batch
least-squares fit or an ML correction layered on top of one. **But at
outer-tracker-only, the KF's gain over Kasa is small (0.148 vs 0.114)** —
makes sense: there's no "close to the beamline" anchor hit among just 6
outer layers for the sequential weighting to exploit, so the KF's real
advantage (weighting the tight inner constraint properly) isn't available
when there's no inner hit to weight. The Kasa+boosted-ML combination still
wins outer-only by a wide margin (0.550 vs 0.148) — whatever nonlinear
correction gradient boosting is learning there, it isn't something a
linear-Gaussian KF can capture.

**Result (`kf_boosted.py`): new best, across the board.**

| cutoff (cm) | 0 (all) | 19.5 (outer-only) | 44.4 | 60.3 | 77.4 (<3 hits) |
|---|---|---|---|---|---|
| Kasa alone | r=0.413 | r=0.114 | r=0.050 | r=0.036 | r=0.000 |
| KF alone (tuned) | r=0.903 | r=0.148 | r=0.052 | r=0.036 | r=0.000 |
| Kasa + boosted ML | r=0.838 | r=0.550 | r=0.298 | r=0.211 | r=0.006 |
| **KF + Kasa + boosted** | **r=0.970** | **r=0.600** | **r=0.312** | **r=0.215** | r=0.011 |

Feeding gradient boosting *both* base estimators' predictions (plus raw
hits) beats every single-estimator approach at every cutoff, including the
one that matters most: **outer-tracker-only correlation goes from 0.550 to
0.600**, and median |dxy error| drops from ~9.4μm (plain Kasa) to **4.65μm**
— roughly 2x better than the plain circle fit, and noticeably better than
Kasa-boosted alone. Median error stays flat (~5.5-5.9μm) from cutoff=44.4
through 77.4 even as correlation drops — that's the same shrinkage
behavior noted earlier (regularized model retreats toward the population's
own ~9μm spread as real signal fades), not a new effect.

**Same wall as always, once more:** everything converges into the noise
floor exactly at the <3-hit boundary (cutoff 77.4cm) — no combination of
methods pushes past that. Five independent analyses now (circle fit,
boosted regression, KF, KF+boosted, and the classifier study) all hit the
identical wall. At this point that's about as confident as this project
can get that it's a real, method-independent limit.

**Updated final plot**: `plots/final_learnability_comparison.png` now shows
all five methods together — Kasa and KF alone (weak individually at
outer-only), Kasa-boosted and KF+Kasa-boosted (the two strong methods),
converging to the same wall.

**This is the answer to "best as possible, outer detector alone":**
`KF + Kasa + boosted` (`kf_boosted.py`) is the best result this project
produced — r=0.600, median error 4.65μm, at outer-tracker-only.

## 2026-09-08 — closing out "is it just the circle fit that needs fixing?"

**Problem:** user wanted one more honest check — can a *better circle fit*
(not ML, not KF) get outer-only d0 to a genuinely good estimate. Two
concrete, untried levers: (1) Kasa's algebraic fit has a known bias vs a
true geometric (orthogonal-distance) fit; (2) outer stereo pairs were
deduped to one hit/layer, discarding the upper-sensor hit.

**Approach:** `overnigth/scripts/geometric_circle_fit.py` — nonlinear
least-squares geometric circle fit (Kasa-initialized), run two ways at
cutoff=19.5cm (outer-only): (B) same deduped hits as baseline, (C) both
stereo hits per outer layer, undeduped (mean 13.5 hits/track vs 6.76).

**Result: neither moves the number at all.**

| | Kasa (baseline) | geometric fit (dedup) | geometric fit (stereo pairs) |
|---|---|---|---|
| r | 0.114 | 0.114 | 0.115 |
| median \|err\| | 9.37μm | 9.37μm | 9.37μm |

**Conclusion:** Kasa's algebraic bias was never the bottleneck (geometric
fit is identical), and doubling the hit count via stereo pairs doesn't help
either — those hits sit microns apart in radius, so they add no new lever
arm, just a marginally less noisy copy of the same short baseline. This
confirms (independent of the KF and ML findings above) that the outer-only
ceiling is the missing near-beamline anchor point, not a fixable fit-quality
or point-count problem. **No circle-fit variant gets outer-only d0 to a good
per-track estimate** — the only thing that ever helped was the ML-boosted
calibration (r=0.55-0.6), which is a learned correction, not a better fit,
and is unvalidated on real displaced tracks.
