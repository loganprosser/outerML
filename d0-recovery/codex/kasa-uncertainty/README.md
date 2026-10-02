# Kasa fit uncertainty and pulls

Run `cd codex && .venv/bin/python kasa-uncertainty/run.py`. The script fits the validation tracks at every saved radius cutoff (`r ≥ cutoff`) and writes five fit parameters, a per-track `d₀` uncertainty, pull metrics, and plots here. Energy panels use true `pT` bins.

The raw `d₀` uncertainty propagates independent xy hit errors through the Kasa circle equations. Its hit-error scale is the larger of 0.0001 cm and the circle's radial residual standard error. For each radius, 40% of validation events calibrate one multiplicative uncertainty scale; the plots and metrics use the other events. Pulls are `(fitted d₀ − true d₀) / calibrated σd₀`, with `N(0,1)` dashed. The source data lack hit covariances and material information, so this is an empirical uncertainty model rather than a detector covariance.

Cutoffs with fewer than 20 calibration fits have no calibrated pull (the last cutoff is usually too sparse). Raw fits and uncertainties remain in `predictions.npz`.
