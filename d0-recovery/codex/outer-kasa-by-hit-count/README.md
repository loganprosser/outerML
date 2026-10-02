# Outer Kasa fit by hit count

Fit each track's selected outer hits (`r >= 19.4994 cm`) with the existing
unweighted Kasa fit. For each exact hit count, plot
$\mathrm{RMSE}=\sqrt{\mathrm{mean}[(\hat\theta-\theta)^2]}$, median absolute
error, 68% and 95% absolute-error thresholds, and bias against simulation truth.
`phi` errors are wrapped; `d0` errors are in micrometers. Error curves show
groups with at least 100 tracks; the CSV includes every group. One layer can
contribute multiple hits.
This compares fit quality across hit counts; it does not isolate the effect
of adding a hit to the same track.

Run `../.venv/bin/python run.py`. Plots: `rmse_vs_hit_count.png`,
`robust_error_vs_hit_count.png`, `dxy_error_vs_hit_count.png`. Data:
`rmse_by_hit_count.csv`, `per_track_errors.csv`.
