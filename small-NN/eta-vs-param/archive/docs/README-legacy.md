# Full-detector simulated-hit d0 resolution versus eta

For the concise outer-only FastFit/NN and Codex XGBoost comparison, see
[STRICT_D0_RESOLUTION.md](STRICT_D0_RESOLUTION.md).

Run from the repository root:

```sh
MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python eta-vs-param/plot_d0_resolution_vs_eta.py
```

**These existing plots use the full detector:** all retained pixel and outer
tracker simulated hits (`cutoff=0`). They are kept as a separate full-detector
study. The outer-only FastFit circle versus residual-NN study has separate
outputs described below.

## Outer-only FastFit circle versus residual NN

Run:

```sh
MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python eta-vs-param/plot_outer_only_d0_resolution_vs_eta.py
```

This reads the archived paired predictions from
`../SimToRecoDL/fastfitcompare/plots/paired_validation_predictions.npz`.
That archive contains the deterministic FastFit circle and the canonical
FastFit residual NN evaluated on the **same 4,502 validation rows**. Their
source `../SimToRecoDL/outputCSVs/filtered_particles.csv` has six
outer-tracker hit slots per track, with masks for missing hits and no
pixel-hit features. The script
recreates the original seed-42 validation row order and checks every truth
row against the archive before plotting. It does not mix predictions from
the different `overnight` validation split.

- `eta-vs-param/results/outer_only_paired_d0_tracks.csv`: source row, true
  pT, eta and signed d0, both predictions, and signed residuals.
- `eta-vs-param/results/outer_only_d0_resolution_vs_eta.csv`: paired bin
  counts, residual standard deviations, bootstrap limits, and mean biases.
- `eta-vs-param/plots/outer_only_d0_resolution_vs_eta.png` and
  `outer_only_d0_bias_vs_eta.png`: two-curve plots with no zero-predictor
  control. `outer_only_d0_resolution_vs_eta_combined.png` overlays all pT
  ranges on one axes: color identifies pT and line style identifies method.
  The original full-detector plots remain separate.

The outer-only eta bins are 0.1 wide (nine points from `|eta|=0.05` to
`0.85`), versus the earlier 0.15-wide bins (six points). Bins with fewer
than 20 tracks are omitted so the bootstrap width is not based on very small
samples.

The outer-only plot still bins true **pT** and covers only `|eta|<0.9`.
The linked tkLayout trigger screenshot instead holds total **P** fixed;
its curves must not be overlaid as if the pT bins matched.
On the paired outer-only sample, the residual NN is narrower than the
circle fit in 53 of 60 populated bins. The overall residual standard
deviations are 14.76 and 68.79 micrometers, respectively. True d0 itself
has an 8.80-micrometer spread, so a smaller residual width alone does not
establish useful displaced-track recovery.

The script joins the existing `baseline_circle_fit_predictions.npz` and
`mlp_sweep_predictions.npz` at the zero-radius cutoff. Both were produced from
the same deduplicated `simhit_x/y/z` coordinates and saved validation split. It verifies
their truth arrays against one another and against the original track IDs.

## What this does and does not establish

The screenshot supplied for this study is from the tkLayout
[**Resolution (trigger)** page](https://cms-tklayout.web.cern.ch/reference/OT613_200_IT4025/errorstrigger.html),
under **constant total momentum P, with material**. Its central-region
(`0 < eta < 0.8`) summary lists d0 errors of **948.413, 113.849, and
41.223 micrometers** at P = 1, 10, and 100 GeV respectively. Those are
trigger-configuration predictions. Our curves use all available inner and
outer simulated hits, and bins of true transverse momentum pT. At fixed P,
pT decreases with eta as `P / cosh(eta)`. The trigger screenshot is therefore
not a like-for-like benchmark for these plots.

The same layout's [**Resolution (tracker)** page](https://cms-tklayout.web.cern.ch/reference/OT613_200_IT4025/errorstracker.html)
is a closer detector configuration. Its constant-pT, with-material central
summary gives **53.011, 7.705, and 3.340 micrometers** at pT = 1, 10, and
100 GeV. Even this is not an exact performance comparison: tkLayout reports
predicted track-parameter uncertainty from a detector model, whereas our
curves show the empirical residual spread on a different simulated sample.
Our inputs are **simhits**, not digitized reconstructed hits, and matching
sensor geometry, hit precision, material, and track selection have not been
established. The NN's near-zero-predictor behavior is another reason its
small width should not be presented as a detector-resolution gain.

Outputs:

- `eta-vs-param/results/paired_d0_tracks.csv`: event and track IDs; true pT,
  eta, signed d0; both signed d0 predictions and residuals.
- `eta-vs-param/results/d0_resolution_vs_eta.csv`: track counts, sample standard
  deviation of residuals, 16th/84th percentile bootstrap limits, and mean
  residual in each bin. The `zero` method is the constant d0=0 control.
- `eta-vs-param/plots/d0_resolution_vs_eta.png` and `d0_bias_vs_eta.png`.

Truth `pT` is `abs(1/pca_c)` in GeV, matching the generated PCA pT; `sim_pt`
is also retained. Truth eta is `pca_eta`. Both predicted `d0` values and
truth `pca_dxy` share the tracking ntuple's signed centimeter convention; the
residuals are `(prediction - truth) * 10000` in micrometers. No absolute value
is taken before computing widths or biases. The default plot bins `abs(eta)`
because the example's horizontal axis is nonnegative. This dataset was
selected with `abs(eta) <= 0.9`; it cannot reproduce the example's forward
region without different input tracks.

Each valid bin has at least 20 paired tracks. The standard deviation uses
`ddof=1`; bootstrap limits use 1,000 track resamples per method and bin.
The error bars are uncertainty on the measured width, not detector resolution
predictions. The low-pT intervals are 2-10 and 10-20 GeV; higher intervals
are 20 GeV wide to keep enough tracks per eta bin. Pass `--pt-edges` and
`--eta-edges` to change the binning.

To overlay a **numeric, matching** tkLayout reference, supply a CSV with
`pt_low_gev,pt_high_gev,eta,resolution_um` columns and run:

```sh
MPLCONFIGDIR=/private/tmp/mplconfig codex/.venv/bin/python eta-vs-param/plot_d0_resolution_vs_eta.py --tklayout-csv path/to/tklayout.csv
```

Each tkLayout pT interval must exactly match a plotted interval. The script
draws the reference as a dashed curve and does not use it as an error bar.
The supplied screenshot alone does not identify its pT values, curve labels,
or numeric points, so no reference values are inferred from it.

The sample is a prompt muon gun: true d0 itself has about 9 micrometers of
spread. A near-zero NN predictor can therefore have a narrow residual width
without resolving individual displacements. Compare the NN to the dotted
`Predict d0=0` curve before interpreting any improvement over the circle fit.
