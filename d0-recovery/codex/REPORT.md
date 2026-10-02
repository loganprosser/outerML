# Five-parameter helix reconstruction results

The full run uses 1,436 completely held-out events: 4,562 of 22,512 tracks,
with zero event overlap between training and validation. Outer stereo pairs
were reduced to one lower-sensor measurement per layer, matching the earlier
`overnigth` study. Hits below each radius cutoff were removed before fitting.

## Main d0 result

Correlation is the primary metric. The strongest outer-only method is a
simple circle ensemble: fit the full hit set, refit after leaving out each
hit, fit consecutive triplets, summarize how the inferred circles move, and
combine those quantities with Extra Trees. It reaches **r=0.590**
(`r²=0.348`; event-cluster-bootstrap 95% interval `[0.563, 0.615]`). This is
a statistically clear improvement over raw-hits-plus-circle at `r=0.540`:
the paired bootstrap interval for the correlation gain is `[0.039, 0.062]`.

An orthogonal-distance circle fit alone remains at `r=0.098`, essentially
identical to Kasa. The recoverable information is in the pattern of changes
among local/subset circles, plausibly exposing scattering and extrapolation
bias, rather than in a different global circle objective.

## Sequential Kalman test

A separate test seeds on the three innermost outer hits and updates only with
subsequent outer hits, so no seed measurement is counted twice. Across
effective transverse measurement errors of 50, 150, and 500 micrometers, its
correlation is only `0.035`, `0.036`, and `0.046`; effective process-noise
variants reach only `0.036–0.040`. This is worse than the all-hit circle's
`0.098`. Adding three sequential-Kalman states to the learned circle ensemble
also fails to improve it: Extra Trees changes from `0.590` to `0.587`, while
histogram boosting changes from `0.553` to `0.556`.

The likely reason is physical. `d0` is an inward extrapolation from the first
outer measurement at roughly 24 cm to a micrometer-scale intercept near the
beamline. Random material scattering before and through the outer tracker
changes the locally observed trajectory. Later hits can refine that outer
trajectory, but they cannot reveal the particular random kick that separated
it from the pre-material trajectory at the PCA.

The momentum dependence supports this interpretation. For the best circle
ensemble, held-out outer-only correlation by true-pT quartile is `0.184`
(2–43 GeV), `0.531` (43–88 GeV), `0.685` (88–131 GeV), and `0.796`
(131–199 GeV). The corresponding single-circle values are `0.023`, `0.367`,
`0.584`, and `0.728`. Low-pT tracks scatter more, and they dominate the poor
inclusive correlation.

This strong pT dependence is specific to `d0`. With the outer-only Kasa fit,
`pca_c`, `eta`, `phi`, and `dz` all have correlations above `0.9999` in
nearly every pT quartile (the lowest-pT `dz` value is still `0.999987`). Those
targets span broad physical ranges and are measured by the local outer
trajectory. `d0` alone is a micrometer-scale inward intercept, so it suffers
the severe extrapolation and scattering ambiguity.

## High-pT improvement

For tracks above 130 GeV, Kasa reaches `r=0.724` and the circle ensemble
reaches `r=0.793`. Merely training only on high-pT tracks does not improve
that result (`r=0.785–0.795` across Extra Trees, histogram boosting, and
random forest). Adding a leave-one-track-out vertex estimate made from the
other outer-only tracks in the event raises the circle ensemble to
**`r=0.834` (`r²=0.696`)**. The candidate never contributes its own d0 to
that vertex estimate.

This is an appropriate prompt-track enhancement, not yet a displaced-safe
claim. Although the candidate circle remains available to the model, its
training distribution is entirely prompt; a displaced candidate could be
pulled toward the prompt vertex. It must be trained and validated with
displaced examples before use as an LLP estimator.

## Additional method search

NGBoost was tested with Normal and Laplace predictive distributions on the
same outer-only circle features. Their full-coverage correlations are `0.575`
and `0.574`, below Extra Trees at `0.590`. NGBoost's uncertainty is useful as
a quality score: retaining its 25% lowest-uncertainty tracks raises
correlation to `0.641`, but discards 75% of the sample. It does not outperform
a direct high-pT selection.

Robust XGBoost with pseudo-Huber loss reaches `r=0.600` on the original
circle-feature table. Expanding the inputs from consecutive triplets to all
three-hit combinations drawn from distinct outer layers raises this to the
previous best inclusive result, **`r=0.605` (`r²=0.366`)**. Its event-bootstrap
95% interval is `[0.579, 0.630]`; the paired gain over Extra Trees is
`[0.007, 0.023]`. This is real but modest: the method search improved the
inclusive result, but did not reveal a hidden route to near-perfect d0.

Adding Kalman-inspired information to that exact XGBoost configuration gives
a further small improvement. Three final sequential-EKF states alone produce
only `r=0.6061`. Features describing inward and outward progressive circle
refits—state evolution, update sizes, and next-hit innovations—reach `r=0.6184`;
combining both feature families reaches **`r=0.6187` (`r²=0.383`)**. The paired
gain over the all-triplet baseline is `delta r=0.0135`, with a 95% event-
bootstrap interval `[0.0061, 0.0212]`. At pT >= 130 GeV, correlation improves
from `0.8014` to `0.8170`. This improvement begins above roughly 50 GeV; the
0-25 GeV bin instead declines from `0.135` to `0.111`.

## Hit-feeding study

A direct Kasa benchmark now separates *which* three hits are supplied to the
fit from the fitting algorithm itself. The alternatives are all available
hits, the three nearest, the three farthest, minimum radial span, maximum
radial separation, maximum transverse triangle area, and the first two plus
the farthest. A search over radial-rank templates and these named rules uses
training events only; the selected rule is then frozen for the held-out
events. Every outer-only result below has the same 4,562-track validation
coverage.

For outer-only d0, the training-selected rule is **the two nearest outer hits
plus the farthest hit**. It reaches `r=0.144`, compared with `0.098` using all
outer hits, `0.106` using the nearest three, `0.105` using the most widely
separated three, `0.048` for the shortest-span three, and only `0.017` for
the three farthest. The gain over all outer hits is `delta r=0.046`, with an
event-cluster-bootstrap 95% interval `[0.024, 0.070]`. Thus “largest radii” and “largest separation” are not the
same as the best d0 geometry. The nearest measurements retain the most direct
information about the inward intercept, while one far measurement provides
curvature leverage.

The energy result is stronger but does not rescue low-pT tracks. In fixed
25 GeV bins, two-nearest-plus-farthest rises from `r=0.041` at 0–25 GeV to
`0.301`, `0.440`, `0.630`, `0.701`, `0.756`, `0.795`, and `0.836` through the
175–200 GeV bin. These are ordinary within-bin Pearson correlations: there
is no Gaussian smoothing and the bins are physical energy intervals, not
equal-population quantiles.

Changing detector coverage is much more important than rearranging outer
hits. The same two-nearest-plus-farthest rule gives `r=0.924` with inner and
outer hits available and `r=0.909` using the inner pixels alone, but only
`r=0.144` outer-only. As the minimum retained radius moves outward, its d0
correlation falls from `0.924` at 0 cm to `0.736`, `0.532`, `0.288`, and
`0.144` at the outer-only boundary near 19.5 cm. Values beyond 60 cm have
rapidly falling fit coverage and are shown with a coverage panel so the last
few points are not mistaken for population-level performance.

This selection improves the **raw one-circle baseline**, not the overall
learned result: robust XGBoost over the all-triplet circle feature table still
has the higher inclusive outer-only correlation (`r=0.605`). The feeding
experiment instead identifies a useful inductive bias for the next learned
model: preserve the first two outer measurements explicitly and use distant
hits mainly to establish curvature.

### Missing-hit fallbacks

Two different fallback meanings were checked. At the stacked-module sensor
level, preferring upper and falling back to lower is indistinguishable from
preferring lower and falling back to upper: almost every outer track/layer in
this CSV contains both sides. The optimized correlations are `0.1401` and
`0.1398`, respectively, after enforcing exactly one sensor measurement per
nominal layer.

A radial fallback was also stress-tested. The fit uses all hits above a
preferred radius; if fewer than three exist, it adds the closest available
lower-radius hits until a circle can be fit. This maintains 100% validation
coverage even at preferred radii of 77.4 and 97.2 cm, where strict coverage is
only 8.0% and 0.13%. It does not restore d0 information: fallback correlations
there are only `0.016` and `0.017`. The fallback is therefore useful for
returning a defined fit, but that output should be marked low-quality rather
than treated as recovered d0.

Finally, an exhaustive all-layer sensor-preference search tested all 64 ways
to prefer upper versus lower sensors independently in six outer layers, always
falling back to the other side and retaining every available layer. Training
selected `[upper, lower, upper, upper, upper, lower]`, but validation remained
`r=0.0976`, compared with `r=0.0971` for lower-preferred in every layer. Thus
the earlier `0.144` result is specifically a three-hit geometry selection; no
corresponding gain was found when every outer layer was required.

| Minimum radius | Interpretation | Mean hits | Valid geometric fits | Raw median \|d0 error\| | Raw r | Learned median \|d0 error\| | Learned r |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.0 cm | all inner + outer hits | 10.66 | 4,562 | 2.51 um | 0.388 | 2.96 um | **0.838** |
| 19.5 cm | outer tracker only | 6.78 | 4,562 | 9.20 um | 0.098 | **5.13 um** | **0.540** |
| 44.4 cm | four-ish outer hits | 4.25 | 4,562 | 20.84 um | 0.043 | **5.70 um** | **0.326** |
| 60.3 cm | three-hit edge | 3.13 | 4,554 | 31.81 um | 0.025 | **5.78 um** | **0.232** |
| 77.4 cm | usually fewer than 3 hits | 2.08 | 367 | 55.19 um* | -0.055* | 5.93 um† | 0.011 |

`*` At 77.4 cm the raw error is computed only for the atypical 8.0% of tracks
with at least three surviving measurements. It must not be read as the
performance for all tracks.

`†` The learned model can emit the prompt-population prior when geometry is
missing. Its small median error past the wall is therefore not recovery;
the near-zero correlation correctly shows that it cannot identify which
track has which d0.

The corrected conclusion is that raw geometry is not the best available
estimator. A learned calibration using the ordered hits plus all five fitted
helix parameters raises outer-only correlation from 0.098 to 0.540 and
reduces median absolute error from 9.20 to 5.13 micrometers. Useful learned
signal survives at the three-hit edge (`r=0.232`). It disappears only at the
cutoff leaving fewer than three hits for most tracks, where the geometric
failure rate jumps above 91%. Without a beamline constraint or population
prior, two transverse points cannot identify a displaced circle.

## Circle fit versus EKF

The two curves nearly overlap: at outer-tracker-only, the algebraic and EKF
median errors are 9.22 and 9.20 micrometers, respectively. The EKF does not
materially improve this truth-hit sample. That is consistent with the input:
all hits are already associated, and the CSV has no sensor covariances or
material model for Kalman weighting to exploit. This is a useful negative
result, not evidence that production Kalman filtering has no benefit.

## Interpreting correlation

These simulated prompt tracks have an extremely narrow true-d0 distribution
(roughly micrometer scale). Absolute error and correlation therefore answer
different questions. Median absolute error describes fit resolution;
Pearson r asks whether the small track-to-track truth variation remains
ranked correctly. The learned prediction is visibly shrunken toward zero;
that is expected for an MSE estimator under large measurement noise. Its
strong held-out correlation and binned monotonic trend show that the ranking
signal is real, but this prompt-trained calibration must be revalidated on
realistic displaced tracks before using it for LLP selection.

## Outputs

- `plots/dxy_resolution_vs_cutoff.png`: primary robust d0 resolution curve.
- `plots/dxy_correlation_vs_cutoff.png`: per-track recoverability.
- `plots/dxy_scatter_by_cutoff.png`: direct predicted-versus-true view.
- `plots/dxy_binned_trend.png`: quantile-binned trend, less visually noisy.
- `plots/five_parameter_resolution_vs_cutoff.png`: all five target errors and
  fit availability.
- `plots/learned_dxy_correlation_vs_cutoff.png`: raw versus learned d0 signal.
- `plots/learned_dxy_resolution_vs_cutoff.png`: raw versus learned robust error.
- `plots/learned_dxy_scatter_by_cutoff.png` and
  `plots/learned_dxy_binned_trend.png`: shrinkage and binned recovery views.
- `plots/circle_fit_dxy_scatter_by_cutoff.png`: circle-fit-only prediction
  versus truth, annotated with Pearson correlation and relative RMSE.
- `plots/circle_fit_dxy_pearson_vs_cutoff.png` and
  `plots/circle_fit_dxy_relative_rmse_vs_cutoff.png`: circle-fit-only metrics
  over every radius cutoff.
- `plots/circle_fit_dxy_scatter_by_energy_bin.png`,
  `plots/circle_fit_dxy_pearson_vs_energy.png`, and
  `plots/circle_fit_dxy_relative_rmse_vs_energy.png`: circle-fit comparisons
  versus true pT, showing full-detector and outer-only fits.
- `plots/circle_fit_dxy_pearson_vs_energy_gaussian.png` and
  `plots/circle_fit_dxy_relative_rmse_vs_energy_gaussian.png`: continuous
  local curves formed with a 15 GeV Gaussian pT neighborhood.
- `plots/outer_only_optimal_hit_dxy_scatter_by_energy_bin.png`,
  `plots/outer_only_optimal_hit_dxy_pearson_by_energy.png`, and
  `plots/outer_only_optimal_hit_dxy_relative_rmse_by_energy.png`: direct outer-only
  comparison of all hits against two-nearest-plus-farthest.
- `plots/outer_lower_radius_fallback_dxy_scatter_by_cutoff.png`,
  `plots/outer_lower_radius_fallback_dxy_pearson_vs_cutoff.png`, and
  `plots/outer_lower_radius_fallback_dxy_relative_rmse_vs_cutoff.png`: strict
  preferred-radius selection versus filling missing slots with the closest
  available lower-radius hits, including fit coverage.
- `plots/best_outer_only_dxy_scatter_by_energy.png`,
  `plots/best_outer_only_dxy_pearson_by_energy.png`, and
  `plots/best_outer_only_dxy_relative_rmse_by_energy.png`: energy dependence of the
  best inclusive outer-only all-distinct-triplet XGBoost model.
- `plots/best_outer_only_dxy_scatter_global.png`: predicted-versus-true d0 for
  the same best inclusive outer-only model over the complete validation set.
- `plots/kalman_feature_xgboost_scatter_global.png` and
  `plots/kalman_feature_xgboost_scatter_by_energy.png`: global and binned
  predictions from pseudo-Huber XGBoost augmented with EKF states and
  progressive circle-update diagnostics.
- `plots/kalman_feature_xgboost_pearson_by_energy.png` and
  `plots/kalman_feature_xgboost_relative_rmse_by_energy.png`: direct energy-dependent
  comparison of the all-triplet baseline with the Kalman-inspired extension.
- `plots/*_pull_*.png`: held-out standardized-residual histograms compared
  with $N(0,1)$; see `PULLS.md` for their calibration and limits.
- `plots/outer_only_sequential_kalman_benchmark.png`: subsequent-hit EKF test.
- `plots/outer_only_dxy_correlation_vs_pt.png`: momentum dependence.
- `plots/outer_only_five_parameter_correlation_vs_pt.png`: the corresponding
  Kasa correlations for all five fitted parameters.
- `plots/outer_only_five_parameter_correlation_vs_pt_continuous.png`: smooth
  Gaussian-local correlation curves for all five Kasa parameters, without
  hard pT bins.
- `plots/outer_only_dxy_correlation_vs_pt_continuous.png`: the continuous d0
  comparison between Kasa and the circle ensemble.
- `plots/outer_only_dxy_pred_vs_actual_by_pt_bin.png`: direct Kasa and circle-
  ensemble scatter panels in four pT bins, annotated with Pearson r and the
  calibration slope `cov(pred, actual) / var(actual)`.
- `plots/high_pt_outer_dxy_benchmark.png`: high-pT specialization and
  leave-one-out event-vertex results.
- `plots/ngboost_dxy_correlation_vs_coverage.png`: NGBoost uncertainty triage.
- `plots/novel_outer_dxy_method_summary.png`: progression through the new
  circle-based regressors.
- `plots/dxy_correlation_by_hit_strategy_and_detector.png`: nearest,
  farthest, separated, and training-selected Kasa feeds in the inner, outer,
  and combined detector views.
- `plots/dxy_correlation_vs_radius_by_hit_strategy.png`: hit-feed comparison
  as inner layers are removed, with valid-fit coverage.
- `plots/outer_only_dxy_correlation_vs_energy_by_hit_strategy.png`: fixed
  25 GeV-bin d0 correlations without smoothing.
- `plots/outer_only_five_parameter_correlation_by_hit_strategy.png` and
  `plots/outer_only_five_parameter_correlation_vs_energy_by_hit_strategy.png`:
  corresponding five-parameter comparisons.
- `notebooks/hit_feeding_study.ipynb`: rerunnable result notebook.
- `results/fit_metrics.csv` and `results/fit_predictions.npz`: numerical
  outputs for follow-up analysis.
- `results/learned_dxy_metrics.csv`, learned predictions, and serialized
  models in `models/`: event-held-out calibration artifacts.
