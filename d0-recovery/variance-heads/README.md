# Kasa-conditioned variance heads

This directory starts the uncertainty study without replacing the useful
central prediction from the existing `codex/` work.  At every detector-radius
cutoff, the experiment:

1. keeps the usual associated-hit selection, `hit radius >= cutoff`;
2. makes the same ordered-hit plus five-parameter Kasa feature table used by
   `codex/scripts/train_dxy_calibrator.py`;
3. trains the existing histogram-boosted `d0` mean head; and
4. trains a second histogram-boosted head to predict the conditional squared
   error of that mean prediction.

The variance target is built from three-fold, event-grouped out-of-fold mean
predictions.  A disjoint 20% subset of the training events calibrates one
multiplicative scale factor per cutoff.  The official validation events are
used only once for the reported pulls and coverage.

The reported per-track pull is

```text
(predicted d0 - true d0) / predicted sigma(d0)
```

so a calibrated Gaussian uncertainty has pull mean near zero, pull RMS near
one, and approximately 68% / 95% coverage inside one / two predicted sigmas.
This is a learned predictive uncertainty for prompt simulated tracks, not a
sensor covariance or a production track-fit covariance.

## Run

From this directory:

```bash
./run_all.sh
```

The scripts reuse the prepared data and frozen event split in `../codex/data`.
Outputs are written locally to `models/`, `results/`, and `plots/`.

For a quick smoke test:

```bash
../codex/.venv/bin/python scripts/train_variance_heads.py --limit 1200 --folds 2
../codex/.venv/bin/python scripts/plot_pull_distributions.py
```

The primary figure is `plots/dxy_variance_head_pulls_vs_radius.png`; the full
pull histograms are in `plots/dxy_pull_distributions_by_radius.png`.

