# What algorithm(s) this actually runs

Plain-language walkthrough of the pipeline, in the order the scripts run.
All scripts live in `scripts/`, in this order.

## 1. Data prep (`prepare_dataset.py`)

Takes the full hit dump (every hit, any type, one row per hit — no per-layer
dedup) and:
- Drops `hitType == -1` (a tiny ntuple artifact, 0.13% of hits).
- Dedups outer-tracker stereo pairs: each outer layer has an upper+lower
  sensor reading the *same physical stub*, so keep only the `is_lower==1`
  one — otherwise the same measurement counts twice.
- Computes 10 **radius cutoffs** directly from the data: cluster hits by
  radius (they fall into 10 clean bands — 4 inner pixel layers, 6 outer
  layers), take the midpoint between each consecutive pair. A cutoff means
  "keep only hits with `r >= cutoff`" — this is how "how far out can we go"
  gets simulated: exclude everything closer than the cutoff and see what's
  still possible with what's left.

## 2. The baseline: an algebraic circle fit (`baseline_circle_fit.py`)

No ML at all — classic particle-tracking math. A charged particle in a
magnetic field travels in a helix: a circle in the x-y (transverse) plane,
a straight line in arc-length-vs-z. Two independent linear least-squares
solves:

- **Circle fit (Kasa method)**: given hit (x,y) positions, solve for the
  circle's center and radius via linear algebra (`x²+y² = -2x₀x - 2y₀y - c`,
  a linear system in the unknowns once you square the coordinates). Radius
  gives curvature (→ `pt`), circle center gives the impact parameter `d0`
  (`pca_dxy`) and direction (`pca_phi`).
- **Line fit**: project each hit onto the fitted circle to get its arc
  length from the point of closest approach, then fit `z` vs arc length
  linearly to get `dz` and `eta`.

This needs **at least 3 non-collinear points** to solve — a circle has 3
degrees of freedom (center x, center y, radius), so fewer than 3 points
leaves a whole family of circles fitting equally well, not a unique
answer. That's a hard mathematical fact, not a modeling choice — it's the
wall every method in this project ran into at the same place.

## 3. Plain ML sweep (`ml_sweep.py`, `mlp_sweep.py`)

Tried linear regression, ridge, random forest, histogram gradient boosting,
and a small neural net (3 hidden layers, plain MSE) — all given the raw
hit `(x, y, z, r)` coordinates as input, predicting the 5 track parameters
directly. **This didn't work** — none of them found any real per-track
signal (correlation with truth ≈ 0), even with every hit available. Turned
out to be a feature-representation problem, not a signal-absence problem
(see step 5).

## 4. Correlation analysis (`correlation_analysis.py`)

The metric that actually answers "is it recoverable": **Pearson
correlation** between each method's predicted `dxy` and the true `dxy`,
per track, at each radius cutoff. Unlike RMS/error, this doesn't care how
narrow the population of true values is (this sample's true d0 is only
~9 microns wide — a prompt-vertex muon gun, not real physics data with
genuine large impact parameters — so RMS-against-guessing-zero is a
meaningless bar here). Correlation only asks: does the estimate track the
*right* track's value, better than chance?

## 5. Closing the ML gap: circle-fit-boosted models (`ml_with_circlefit_features.py`)

The fix for step 3's failure: instead of asking a generic model to
rediscover circle geometry from raw coordinates, **give it the circle
fit's own answer as an extra input feature** (its predicted curvature,
phi, eta, dxy, dz), and let gradient boosting learn a *correction* to that
answer using everything else. This is the same idea as the project's
earlier "FastFit residual network" — predict a correction on top of a fast
deterministic estimate rather than the raw target from scratch. Roughly
**doubled** the achievable correlation over the plain circle fit at every
cutoff (0.413 → 0.838 with all hits; 0.114 → 0.550 outer-tracker-only).

## 6. Synthetic displaced tracks (`inject_displaced.py`)

The real physics question isn't "predict d0 to the micron," it's "can I
tell this track apart from a boring one." This sample has no genuinely
displaced tracks (all true d0 ≈ 9μm), so synthetic ones were built with
**exact geometry, not simulation**:
- Every real track's true helix is fully known (`pca_c`, `pca_phi`,
  `pca_dxy` determine the circle exactly) — invert those to get the
  circle's center and radius.
- Shift the impact parameter to a new value (100μm-2mm, log-uniform —
  well above the ~9μm prompt spread).
- Recompute where each of the track's real hits would land: solve the
  **circle-circle intersection** between the shifted trajectory circle and
  each layer's radius (a layer is, to first approximation, a circle of
  fixed radius centered on the beamline) — pick whichever of the two
  intersection points is closest in angle to the original hit, to stay on
  the correct branch of the trajectory.

This is exact for a pure helix; it does *not* re-simulate multiple
scattering for the synthetic copy, so these hits are geometrically cleaner
than a real displaced track's would be — a known simplification, not a
hidden one.

## 7. Triage classifier (`train_displaced_classifier.py`)

A binary classifier: given a track's outer-only (or cutoff-limited) hits,
predict prompt vs displaced. Two things compared, same boosted-feature
trick as step 5:
- **Free baseline**: just threshold `|circle fit's predicted dxy|` — zero
  training, reuses the deterministic fit directly.
- **Boosted classifier**: `HistGradientBoostingClassifier` (gradient-
  boosted decision trees) given raw hits + the circle fit's own predicted
  params, same as step 5's regression setup.

Both plotted as **ROC-AUC** vs radius cutoff — the standard way to score a
binary classifier independent of any particular decision threshold. Outer-
tracker-only alone gets AUC≈0.99-0.998 (near-perfect separation), holding
up down to 3 surviving layers, then collapsing to chance (AUC≈0.5) at
the exact same <3-hit wall the circle fit hits geometrically.

## Why gradient boosting specifically, not the fancier options

`HistGradientBoostingRegressor`/`Classifier` (scikit-learn's histogram-
based gradient boosting) won essentially every comparison here over ridge
regression, random forest, and a small MLP — it's the standard "strong
default" for tabular data with a modest feature count and no image/sequence
structure, handles nonlinear interactions well without much tuning, and is
fast enough to sweep 10 cutoffs in minutes. Nothing fancier (deep nets,
transformers) was tried — this project deliberately stayed at "basic ML on
tabular features," per the original ask.
