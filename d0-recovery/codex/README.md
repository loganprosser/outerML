# CMS-inspired five-parameter helix fit

This directory reconstructs the five perigee/PCA track parameters
`(pca_c, pca_eta, pca_phi, pca_dxy, pca_dz)` from the hit-level CSV and asks
how the answer degrades when hits inside an increasing radius are removed.
The primary target is `pca_dxy` (`d0`, the transverse impact parameter).

Two deterministic fits are compared:

1. `algebraic_circle`: the same Kasa circle plus z-versus-arc baseline used
   in `../overnigth`.
2. `iterated_ekf`: a five-state helical fit. It predicts the `(phi, z)`
   measurement where the helix crosses each cylindrical hit radius, then
   applies sequential extended-Kalman updates and relinearizes for three
   passes. The Kasa result is its initial seed.

A third stage, `train_dxy_calibrator.py`, learns only the difficult `d0`
component with histogram gradient boosting. It receives the radial hit slots
and the algebraic fit's five outputs, so it learns a correction to known
geometry rather than rediscovering tracking from raw coordinates. Entire
events—not individual tracks—are held out from training.

This is deliberately called **CMS-inspired**, not the CMS production
fitter. The CSV already associates hits to tracks and contains neither hit
covariance matrices nor a detector-material map. Consequently this code
fits an already-found track and uses configurable effective measurement
errors; it cannot reproduce combinatorial track finding, magnetic-field
inhomogeneity, material propagation, or CMSSW's exact covariance model.

## Run

From this directory:

```bash
./run_all.sh
```

For a quick check after data preparation:

```bash
UV_CACHE_DIR=/tmp/outerml-uv-cache uv run python scripts/run_sweep.py --limit 100
UV_CACHE_DIR=/tmp/outerml-uv-cache uv run python scripts/plot_results.py
```

Outputs are placed in `results/` and `plots/`. The cutoff convention is
"retain hits with `r >= cutoff`". About 19.5 cm is outer-tracker-only;
about 77.4 cm leaves fewer than three layers for most tracks, so an
unconstrained displaced circle is no longer identifiable.

The main learned comparison is
`plots/learned_dxy_correlation_vs_cutoff.png`.
The outer-only circle-method comparison is
`plots/outer_only_circle_method_benchmark.png`.

See `PULLS.md` for the held-out standardized-residual distributions and why
their Gaussian reference is not a detector-uncertainty pull.

The hit-feeding study in `notebooks/hit_feeding_study.ipynb` compares all
available hits, nearest/farthest triplets, shortest and widest radial spans,
maximum transverse area, two-nearest-plus-farthest, and a triplet rule chosen
on training events only. Its energy plots use fixed 25 GeV bins with no
Gaussian smoothing.

For a concise inventory of every deterministic hit combination, Kalman test,
and learned d0 model with its correlation, see `METHODS_SUMMARY.md`.
