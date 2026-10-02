# How to measure d0 sigma

For either the raw Kasa prediction or the learned prediction, evaluate only on
the held-out validation tracks and form one residual per track:

```text
residual_i = predicted_d0_i - simulated_d0_i
```

Convert centimeters to micrometers with `residual_um = residual_cm * 1e4`.

## Dataset-level resolution

The conventional residual standard deviation is

```text
bias  = mean(residual)
sigma = sqrt(sum((residual_i - bias)^2) / (N - 1))
```

This measures the width after removing the mean bias. RMSE is different:

```text
RMSE = sqrt(mean(residual_i^2))
```

RMSE includes both bias and width.

Because the raw Kasa residuals have large non-Gaussian tails, also report a
robust 68% width:

```text
sigma_68 = (percentile(residual, 84.135)
            - percentile(residual, 15.865)) / 2
```

For a centered Gaussian distribution, `sigma`, `sigma_68`, and the 68.27th
percentile of `abs(residual)` are approximately equal. Large differences
between them expose tails or asymmetry.

## Current outer-only values

These values use all 4,562 held-out tracks at `r >= 19.4994 cm`:

| d0 estimator | Bias (um) | Standard deviation (um) | Robust sigma_68 (um) | 68.27% absolute residual (um) |
|---|---:|---:|---:|---:|
| Raw Kasa | -1.11 | 74.94 | 16.30 | 16.39 |
| Learned histogram boosting | +0.07 | 7.91 | 7.60 | 7.61 |

The raw Kasa standard deviation is much larger than its central 68% width
because a small number of extreme residuals dominate the squared statistic.
For presentation, the robust `sigma_68` is the clearer core-resolution number,
but the standard deviation or tail fractions should accompany it so the tails
are not hidden.

## Per-track predicted sigma

The raw Kasa implementation and the learned histogram-gradient-boosting model
are both point estimators. They do **not** currently output a sigma for each
individual track.

To obtain a per-track uncertainty:

- Kasa would need hit covariance assumptions followed by covariance propagation
  through the circle and longitudinal fits, or a bootstrap/resampling model.
- The learned model would need a distributional or quantile objective followed
  by uncertainty calibration on held-out data.

The repository already contains an outer-only NGBoost experiment that predicts
a distributional scale per track. Its Normal version has a median predicted
scale of 6.31 um, while its actual held-out residual standard deviation is
7.38 um; only 64.5% of residuals fall within one predicted scale instead of the
Gaussian target of about 68.3%. Therefore those per-track scales exist, but are
not yet perfectly calibrated and should not be presented as final one-sigma
errors without an additional calibration step.
