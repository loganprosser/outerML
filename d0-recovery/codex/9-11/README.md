# September 11 presentation material

This directory collects the current hit-selection explanation, held-out
prediction plots, and headline correlations for the outer-hit helix study.

## What we currently do

For each already-associated simulated track, preprocessing selects pixel and
outer-tracker measurements and sorts them by radius. A cutoff then removes all
hits with `r < cutoff`, allowing us to repeat the fit while moving progressively
outward through the detector.

The algebraic fit has two parts:

1. An unweighted Kasa circle fit in `(x, y)` produces signed inverse transverse
   momentum (`pca_c = q/pT`), `phi0`, and `d0`.
2. A linear fit of `z` against arc length around that circle produces `eta` and
   `z0` (`pca_dz`).

The learned model currently calibrates only `d0`. Training and validation use
disjoint simulated events.

For exact hit-selection behavior and the upper/lower sensor caveats, see
[`HIT_SELECTION.md`](HIT_SELECTION.md).

## Plot index

### d0

- [`plots/d0/learned_dxy_scatter_by_cutoff.png`](plots/d0/learned_dxy_scatter_by_cutoff.png): learned `d0` at all ten radial cutoffs.
- [`plots/d0/kasa_dxy_scatter_by_cutoff.png`](plots/d0/kasa_dxy_scatter_by_cutoff.png): raw Kasa `d0` at all ten radial cutoffs.

### Transverse momentum

- [`plots/pt/pt_scatter_by_cutoff.png`](plots/pt/pt_scatter_by_cutoff.png): `pT = 1/|pca_c|` from the Kasa circle radius at all ten cutoffs.

### All parameters

- [`plots/all/all_parameters_scatter_by_cutoff.png`](plots/all/all_parameters_scatter_by_cutoff.png): all five native helix parameters at five representative cutoffs.
- `plots/all/pca_*_scatter_by_cutoff.png`: one ten-cutoff figure for each native parameter.
- [`plots/all/correlation_by_cutoff.png`](plots/all/correlation_by_cutoff.png): correlation summary versus minimum retained radius.
- [`plots/current_correlations.csv`](plots/current_correlations.csv): numerical values behind the correlation summary.

## Current outer-only result

At `r >= 19.4994 cm`, all 4,562 held-out tracks have a valid geometric fit.
The primary `d0` Pearson correlations are:

| Method | Pearson r |
|---|---:|
| Raw Kasa `d0` | 0.0983 |
| Learned calibrated `d0` | **0.5397** |

Here `r` in “Pearson r” means correlation, while `r` in the cutoff means
cylindrical detector radius. See [`CURRENT_R.md`](CURRENT_R.md) for the other
parameters.

## Reproducing the plots

From the repository root:

```bash
UV_CACHE_DIR=/tmp/outerml-uv-cache uv run python 9-11/generate_presentation_plots.py
```

The generator reads the existing held-out prediction archives in `results/`
and writes only inside `9-11/`.
