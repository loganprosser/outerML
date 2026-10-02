# Algorithm and parameter conventions

## State

The fitted state is the same five-value PCA/perigee representation stored in
the CSV:

- `pca_c`: signed inverse-transverse-momentum-like curvature. The transverse
  curvature in cm^-1 is `0.0113921134 * pca_c` for a 3.8 T field.
- `pca_eta`: pseudorapidity; the longitudinal slope is `sinh(eta)`.
- `pca_phi`: momentum azimuth at the transverse point of closest approach.
- `pca_dxy`: signed transverse impact parameter (`d0`) in cm.
- `pca_dz`: z at the PCA, in cm.

For transverse path length `s`, the ideal helix is a circle in `(x,y)` and
`z(s) = pca_dz + s*sinh(pca_eta)`.

## Algebraic seed

`algebraic_seed` solves the Kasa linear circle equations in `(x,y)`, infers
the direction/sign from radially ordered hits, converts the center and radius
to `(pca_c, pca_phi, pca_dxy)`, and fits z linearly against circular arc
length for `(pca_eta, pca_dz)`.

## Iterated extended Kalman fit

The EKF uses the five PCA parameters directly as its state. At each hit's
observed cylindrical radius, the nonlinear measurement model intersects the
candidate helix with that cylinder and predicts `(phi_hit, z_hit)`. A
numerical 2-by-5 Jacobian linearizes that model, followed by a standard
Kalman state/covariance update in increasing-radius order. Three passes
relinearize the trajectory. A five-sigma innovation cap limits the effect of
overlap hits and scattering excursions.

The effective defaults are 150 micrometers in `r*phi` and 500 micrometers in
z. They are configuration assumptions, not uncertainties read from this
sample; the CSV does not contain measurement covariance matrices.

## What this does and does not reproduce

This is a helix **fitter** on hits that the simulation has already associated
to a particle. It reproduces the relevant mathematical structure of a
CMS-style sequential fit, but not CMSSW's combinatorial Kalman track finder.
The missing ingredients include seed/projection hit finding, detector-surface
covariances, material effects and process noise, magnetic-field variations,
outlier logic, and the exact CMSSW parameterization.

The comparison with the algebraic fit is intentional. On ideal, already
associated truth hits, both fits should be close. A Kalman method's principal
advantage appears when realistic heterogeneous uncertainties and material
process noise are available.

## Learned d0 calibration

The deterministic fit has high absolute resolution but weak correlation on
this prompt-only sample because the true track-to-track d0 spread is smaller
than the extrapolation noise. A `HistGradientBoostingRegressor` is therefore
trained specifically for d0 using the ordered hit slots plus all five
algebraic-fit parameters. This lets it learn curvature/angle-dependent biases
in the simple fit. The validation partition consists of completely unseen
events (1,436 events / 4,562 tracks), with zero event overlap with training.

Because an MSE model shrinks noisy estimates toward the population mean,
Pearson correlation and a quantile-binned trend must be read alongside raw
scatter and absolute error. This calibration is established only for the
prompt distribution in the source CSV; it is not evidence of equivalent
performance on genuinely displaced tracks.
# Hit-selection variants

The hit-feeding benchmark keeps the Kasa objective fixed and changes only
the measurements supplied to it. Hits are ordered by cylindrical radius.
`innermost_3` and `outermost_3` take the corresponding endpoints;
`shortest_span_3` minimizes `r_max-r_min`; `widest_separated_3` maximizes the
smaller adjacent radial gap (then the total span); `max_xy_area_3` maximizes
the transverse triangle area; and `first_2_plus_farthest` combines the two
nearest measurements with the radial endpoint.

The `training_optimal` label is not chosen from validation results. Twenty
templates over six fractional radial slots plus the named geometry rules are
ranked by d0 Pearson correlation on complete training events. The winning
rule is frozen and evaluated on the unchanged held-out events. Fractional
templates always map to three distinct hit ranks, avoiding occupancy-based
selection bias.
