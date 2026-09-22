# First variance-head results

## Setup

- The frozen split contains 17,950 training tracks and 4,562 validation
  tracks, with no event shared across the two populations.
- Hit selection follows the previous radius sweep exactly: keep every
  associated measurement with `r >= cutoff`.
- The central `d0` prediction is the established histogram-boosted model on
  ordered hit slots plus the five-parameter Kasa fit.  Its held-out values
  reproduce the prior learned-prediction results.
- The variance head learns squared residuals from three-fold event-grouped
  out-of-fold central predictions.  A separate 20% of training events sets a
  single multiplicative sigma calibration.  Validation truth is not used to
  train or calibrate either head.

## What changes farther out

| Minimum radius | Mean-head Pearson r | Median predicted sigma(d0) | Pull mean | Pull RMS | 1-sigma coverage | 2-sigma coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 cm | 0.838 | 4.53 um | +0.019 | 0.985 | 69.1% | 96.2% |
| 19.5 cm | 0.540 | 7.48 um | +0.009 | 1.019 | 66.7% | 95.4% |
| 44.4 cm | 0.326 | 8.68 um | +0.003 | 1.017 | 66.7% | 94.9% |
| 60.3 cm | 0.232 | 8.84 um | +0.001 | 1.017 | 66.4% | 95.0% |
| 77.4 cm | 0.011 | 9.12 um | +0.002 | 1.024 | 65.7% | 95.0% |
| 97.2 cm | -0.017 | 9.15 um | +0.001 | 1.026 | 65.9% | 95.2% |

The pull distributions remain centered and close to unit width as inner hits
are removed.  Their cores become slightly too narrow at large radius—the
one-sigma coverage falls from 69.1% to about 66%—but two-sigma coverage stays
near the Gaussian 95.45% reference.

The head also contains per-track information rather than only learning a
global scale.  On validation, the Pearson correlation between predicted sigma
and absolute error is 0.50 with all hits, 0.33 at the outer-only boundary, and
about 0.27 beyond the three-layer wall.  At outer-only, the lowest predicted-
sigma quartile has a 3.65 um median absolute error versus 7.75 um in the
highest-sigma quartile.

## Interpretation

The uncertainty estimate degrades gracefully while the central prediction
loses detector information.  At 77 cm and beyond, however, the central
correlation is approximately zero.  A well-calibrated pull there means the
head correctly describes the width of a prior-like prompt population; it does
not mean the individual track's `d0` was recovered.  These sigmas are learned
predictive uncertainties for this prompt simulation, not intrinsic sensor
measurement errors and not a replacement for a physical covariance model.

