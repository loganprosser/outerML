
#!/usr/bin/env python3
"""A heavily commented first track-fit uncertainty demo.

Run:
    python -m pip install numpy matplotlib
    python track_fit_sigma_demo.py
    python track_fit_sigma_demo.py --sigma 0.04 --trials 10000 --show

Outputs: console explanations and track_fit_sigma_demo.png beside this file.
Only NumPy and Matplotlib are required. --show opens the plot interactively.

READING GUIDE
1. Generate a known parabolic track and noisy measurements.
2. Fit its three parameters with weighted least squares.
3. Obtain parameter SIGMAS from the parameter COVARIANCE matrix.
4. Propagate that covariance to the predicted track position.
5. Repeat measurements to check whether those sigmas are correct.

Reference: Paul Avery, Applied Fitting Theory I, Sections 2, 3 and 8
https://www-f9.ijs.si/~matevz/docs/EaveryFitting/fitting/fitting1.pdf
Section 8 (printed pp. 17-18) uses y = a + b*x + c*x**2.

WHY START HERE INSTEAD OF KASA?
This model is linear in its PARAMETERS, even though the track is curved.
With exact x positions and Gaussian y errors, the covariance below is exact.
That lets us learn uncertainty without nonlinear approximation or Kasa bias.
For this example we declare the parabola to be the exact simulated truth.
For a real track it is only a local approximation; c is approximately half
the signed geometric curvature for small slopes, not generally q/pT.

ASSUMPTIONS
- All hits belong to this track; x is known exactly.
- Each measured y has independent, zero-mean Gaussian measurement noise.
- Detector resolution sigma is KNOWN, and the model is correct.
- No scattering, energy loss, misalignment, or uncertainty in x is included.
Changing those assumptions requires changing the model/covariance.
"""

import argparse
from pathlib import Path

import numpy as np


def design_matrix(x):
    """Map parameters alpha = [a, b, c] into predicted hit positions.

    A has N rows (hits), 3 columns (parameters):
        A[i] = [1, x_i, x_i**2]
    so (A @ alpha)[i] = a + b*x_i + c*x_i**2.
    A is also the derivative/Jacobian of our predictions wrt alpha.
    """
    return np.column_stack((np.ones_like(x), x, x**2))


def fit_track(x, y, sigma_y):
    """Return point estimates AND their covariance, plus goodness of fit.

    Measurement covariance V is N by N: V = diag(sigma_y**2).
    Parameter covariance C is 3 by 3: these are DIFFERENT matrices!

    Minimize chi2 = (y - A alpha).T V^-1 (y - A alpha).
    Setting its derivative to zero gives the normal equations:
        (A.T V^-1 A) alpha_hat = A.T V^-1 y.

    Algebraically:
        alpha_hat = (A.T V^-1 A)^-1 A.T V^-1 y
        C         = (A.T V^-1 A)^-1.

    WHY IS C THE PARAMETER COVARIANCE?
    Write y = A alpha_true + epsilon, Cov(epsilon) = V, and
    B = (A.T V^-1 A)^-1 A.T V^-1. Then
        alpha_hat - alpha_true = B epsilon,
        Cov(alpha_hat) = B V B.T = (A.T V^-1 A)^-1.
    Thus we do not need to know alpha_true to calculate the uncertainty!

    Numerically we whiten the data, then use QR rather than explicitly
    inverting V or solving normal equations (which square conditioning).
    Dividing each row by its sigma makes its measurement noise variance 1:
        Aw = V^-1/2 A, yw = V^-1/2 y.
    QR gives Aw = Q R with Q.T Q = I. Therefore:
        alpha_hat = solve(R, Q.T yw)
        C = (R.T R)^-1 = R^-1 R^-T.
    """
    A = design_matrix(x)
    sigma_y = np.broadcast_to(np.asarray(sigma_y, dtype=float), y.shape)
    if np.any(sigma_y <= 0) or not np.all(np.isfinite(sigma_y)):
        raise ValueError("Every hit sigma must be finite and positive.")
    Aw = A / sigma_y[:, None]
    yw = y / sigma_y
    if np.linalg.matrix_rank(Aw) < 3:
        raise ValueError("Need at least three distinct x positions.")
    Q, R = np.linalg.qr(Aw, mode="reduced")
    alpha_hat = np.linalg.solve(R, Q.T @ yw)
    R_inverse = np.linalg.solve(R, np.eye(3))
    covariance = R_inverse @ R_inverse.T

    residuals = y - A @ alpha_hat
    chi2 = np.sum((residuals / sigma_y)**2)
    dof = len(y) - 3  # Three fitted parameters use three degrees of freedom.

    # Do NOT multiply covariance by chi2/dof when hit sigmas are known.
    # With known noise, the formula above already has the correct scale.
    # chi2/dof fluctuates around 1; it need not equal 1 on an individual fit.
    return alpha_hat, covariance, residuals, chi2, dof


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sigma", type=float, default=0.02,
                        help="Known y measurement resolution in cm (default: 0.02)")
    parser.add_argument("--hits", type=int, default=12)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("--sigma must be finite and positive")
    if args.hits < 4 or args.trials < 2:
        parser.error("Use at least 4 hits and 2 trials")

    # 1. TOY DETECTOR AND TRUTH
    # Positions and hit uncertainties use cm. Consequently a has units cm,
    # b has units cm/cm (dimensionless), and c has units 1/cm.
    # The first measurement is away from x=0: predicting the intercept a
    # requires extrapolation, much like inferring a track near the origin.
    rng = np.random.default_rng(args.seed)
    x = np.linspace(1.0, 10.0, args.hits)
    alpha_true = np.array([0.15, 0.08, 0.012])
    sigma_y = np.full(args.hits, args.sigma)
    A = design_matrix(x)
    y_true = A @ alpha_true
    y_observed = y_true + rng.normal(0.0, sigma_y)

    # 2. ONE FIT: values and sigmas come out together.
    alpha_hat, C, residuals, chi2, dof = fit_track(x, y_observed, sigma_y)
    parameter_sigma = np.sqrt(np.diag(C))
    correlation = C / np.outer(parameter_sigma, parameter_sigma)

    print("\nMODEL: y = a + b*x + c*x^2; x,y in cm")
    print(f"Known per-hit sigma_y = {args.sigma:g} cm; {args.hits} hits")
    print("\nParameter        truth       fitted     reported sigma")
    for name, truth, estimate, sig in zip(("a [cm]", "b [1]", "c [1/cm]"),
                                         alpha_true, alpha_hat, parameter_sigma):
        print(f"{name:10s} {truth:11.6f} {estimate:11.6f} {sig:15.6f}")
    print("\nParameter covariance C (rows/columns: a, b, c):")
    print(C)
    print("\nParameter correlations (dimensionless):")
    print(correlation)
    print(f"\nchi2 = {chi2:.3f}, dof = {dof}, chi2/dof = {chi2/dof:.3f}")

    # OPTIONAL ALTERNATIVE: suppose the common hit sigma were UNKNOWN.
    # Under the same correct-model/equal-independent-noise assumptions:
    #     sigma_hit_hat^2 = sum(residuals^2)/(N-3).
    # Then C_estimated = sigma_hit_hat^2 * (A.T A)^-1.
    # This scale is itself noisy. Standardized parameters then follow a
    # Student t distribution, not exactly N(0,1). We only print the estimate;
    # the primary demo and plots keep using the KNOWN input resolution.
    # Exactly 3 hits leave zero residual degrees of freedom: you cannot
    # estimate noise from an exact three-point parabola (or circle).
    sigma_from_residuals = np.sqrt(residuals @ residuals / dof)
    print(f"If noise were unknown: residual-based sigma_hit = {sigma_from_residuals:.6f} cm")

    # 3. PROPAGATE PARAMETER UNCERTAINTY TO THE PREDICTED CURVE
    # At x*, the mean curve value is y* = h alpha, h = [1,x*,x*^2].
    # Var(y*) = h C h.T: keep cross terms! Parameters are correlated.
    # This is uncertainty in the estimated underlying curve, NOT scatter
    # of a future measured hit. For an independent future hit:
    #     variance_new_hit = h C h.T + sigma_hit^2.
    # Neither band includes model error or uncertainty in x.
    x_plot = np.linspace(0.0, 11.0, 400)
    H = design_matrix(x_plot)
    y_fit_plot = H @ alpha_hat
    mean_sigma = np.sqrt(np.sum((H @ C) * H, axis=1))
    future_hit_sigma = np.sqrt(mean_sigma**2 + args.sigma**2)

    # 4. MONTE CARLO: repeat the SAME true track with fresh noise.
    # This tests uncertainty, not performance over different track shapes.
    # Each row of estimates contains [a_hat, b_hat, c_hat] for one experiment.
    estimates = np.empty((args.trials, 3))
    chi2_values = np.empty(args.trials)
    for trial in range(args.trials):
        y_trial = y_true + rng.normal(0.0, sigma_y)
        fitted, _, _, trial_chi2, _ = fit_track(x, y_trial, sigma_y)
        estimates[trial] = fitted
        chi2_values[trial] = trial_chi2

    # Pull = estimation error / reported standard deviation.
    # With this exact linear Gaussian model and KNOWN sigma:
    # every parameter pull is marginally N(0,1). Pulls for different
    # parameters are correlated; they are not three independent tests.
    pulls = (estimates - alpha_true) / parameter_sigma
    empirical_sigma = estimates.std(axis=0, ddof=1)
    coverage = np.mean(np.abs(pulls) <= 1, axis=0)
    print(f"\nVALIDATION OVER {args.trials} INDEPENDENT NOISY TRACKS")
    print("Parameter   predicted SD   observed SD    pull mean   pull SD   +/-1sigma coverage")
    for i, name in enumerate(("a", "b", "c")):
        print(f"{name:9s} {parameter_sigma[i]:12.6f} {empirical_sigma[i]:13.6f}"
              f" {pulls[:, i].mean():12.3f} {pulls[:, i].std(ddof=1):9.3f}"
              f" {coverage[i]:17.1%}")
    print(f"Mean chi2/dof: {chi2_values.mean()/dof:.3f} (expected: 1)")
    print("Target: predicted SD ~ observed SD; pull mean ~ 0; pull SD ~ 1;")
    print("        about 68.3% of +/-1sigma intervals contain the true parameter.")

    # 5. VISUAL SUMMARY (works without a display; --show is optional).
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax = axes[0, 0]
    ax.fill_between(x_plot, y_fit_plot-future_hit_sigma, y_fit_plot+future_hit_sigma,
                    color="#bfd8ed", alpha=0.5, label="Future hit +/- 1 sigma")
    ax.fill_between(x_plot, y_fit_plot-mean_sigma, y_fit_plot+mean_sigma,
                    color="#3f8cc9", alpha=0.4, label="Mean curve +/- 1 sigma")
    ax.plot(x_plot, H @ alpha_true, "--", color="#cc5a29", label="True track")
    ax.plot(x_plot, y_fit_plot, color="#185480", label="Fitted track")
    ax.errorbar(x, y_observed, yerr=sigma_y, fmt="o", color="#22313f",
                markersize=4, capsize=3, label="Measured hits +/- sigma_y")
    ax.set(xlabel="x [cm] (exact)", ylabel="y [cm]", title="One track: estimate and uncertainty")
    ax.legend(fontsize=8)

    t = np.linspace(-4, 4, 300)
    standard_normal = np.exp(-t**2/2) / np.sqrt(2*np.pi)
    for i, ax in enumerate(axes.flat[1:]):
        name = ("a", "b", "c")[i]
        ax.hist(pulls[:, i], bins=45, density=True, color="#3f8cc9", alpha=0.7)
        ax.plot(t, standard_normal, color="#cc5a29", linewidth=2, label="N(0, 1)")
        ax.set(xlabel=f"({name}_fit - {name}_true) / sigma_{name}",
               ylabel="Probability density",
               title=f"{name} pulls: mean {pulls[:,i].mean():.3f}, SD {pulls[:,i].std(ddof=1):.3f}")
        ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle("Track fitting: point estimates become estimates with sigmas", fontsize=15)
    output = Path(__file__).resolve().with_suffix(".png")
    fig.savefig(output, dpi=170)
    print(f"\nSaved plot: {output}")
    if args.show:
        plt.show()
    plt.close(fig)

    # THINGS TO TRY NEXT
    # - Double --sigma: parameter sigmas should double for fixed geometry.
    # - Increase --hits: repeated measurements should improve precision.
    # - Move hits farther from x=0: inspect extrapolation uncertainty on a.
    # - Try unequal known sigma_y values in main(); fit_track already supports
    #   them. The unknown-common-noise estimate above would no longer apply.
    # - For nonlinear geometric circle fitting, replace A by the Jacobian at
    #   the fitted solution. Covariance becomes a LOCAL approximation; Kasa's
    #   algebraic residuals do not have the same noise as physical distances.


if __name__ == "__main__":
    main()
