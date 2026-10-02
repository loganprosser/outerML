"""Five-parameter algebraic seed and CMS-inspired iterated EKF helix fit.

The state is [q/pT-like curvature, eta, phi0, d0, z0] at the transverse
point of closest approach. Measurements are (phi, z) at each hit's observed
cylindrical radius. This is a fitting study, not CMSSW track building: hit
association is already supplied by the CSV.
"""

from __future__ import annotations

import numpy as np

from common import wrap_angle

# kappa[1/cm] = this factor * pca_c. Matches the existing project's CMSSW
# convention at B=3.8 T, where pca_c is signed inverse transverse momentum.
PCA_C_TO_KAPPA = 0.01 * 2.99792458e8 * 3.8 * 1e-9


class FitError(RuntimeError):
    pass


def _curvature_sign(hits: np.ndarray, center: np.ndarray) -> float:
    tangent = np.diff(hits[:, :2], axis=0)
    radial = hits[:-1, :2] - center
    cross = tangent[:, 0] * radial[:, 1] - tangent[:, 1] * radial[:, 0]
    value = float(np.mean(cross))
    return 1.0 if np.isclose(value, 0.0) else float(np.sign(value))


def algebraic_seed(hits: np.ndarray) -> np.ndarray:
    """Kasa xy circle plus z-versus-arc fit, returning the five PCA values."""
    if len(hits) < 3:
        raise FitError("at least three hits are required")
    x, y, z = hits[:, 0], hits[:, 1], hits[:, 2]
    design = np.column_stack([x, y, np.ones_like(x)])
    coefficients, _, rank, _ = np.linalg.lstsq(design, -(x * x + y * y), rcond=None)
    if rank < 3:
        raise FitError("collinear hits")
    a, b, constant = coefficients
    center = np.array([-0.5 * a, -0.5 * b])
    radius_squared = float(center @ center - constant)
    if not np.isfinite(radius_squared) or radius_squared <= 0:
        raise FitError("invalid circle radius")
    radius = np.sqrt(radius_squared)
    sign = _curvature_sign(hits, center)

    phi_geometry = wrap_angle(np.arctan2(center[0], -center[1]))
    d_geometry = radius - np.linalg.norm(center)
    phi0 = phi_geometry if sign > 0 else wrap_angle(phi_geometry + np.pi)
    d0 = d_geometry if sign > 0 else -d_geometry

    angles = np.unwrap(np.arctan2(y - center[1], x - center[0]))
    arc = radius * (angles - angles[0])
    if np.mean(np.diff(arc)) < 0:
        arc = -arc
    center_norm = np.linalg.norm(center)
    pca_xy = center * (1.0 - radius / center_norm)
    pca_angle = np.arctan2(pca_xy[1] - center[1], pca_xy[0] - center[0])
    pca_angle += 2.0 * np.pi * np.round((np.mean(angles) - pca_angle) / (2.0 * np.pi))
    s_pca = radius * (pca_angle - angles[0])
    if np.mean(np.diff(angles)) < 0:
        s_pca = -s_pca
    arc_from_pca = arc - s_pca
    (z0, tan_lambda), *_ = np.linalg.lstsq(
        np.column_stack([np.ones_like(arc_from_pca), arc_from_pca]), z, rcond=None
    )
    eta = np.arcsinh(tan_lambda)
    return np.array([sign / (PCA_C_TO_KAPPA * radius), eta, phi0, d0, z0])


def predict_at_radius(state: np.ndarray, radius: float) -> np.ndarray:
    """Predict (global phi, z) at the first outward cylinder intersection."""
    pca_c, eta, phi0, d0, z0 = state
    kappa = PCA_C_TO_KAPPA * pca_c
    if not np.isfinite(state).all() or abs(kappa) < 1e-9:
        raise FitError("invalid state curvature")
    trajectory_radius = abs(1.0 / kappa)
    pca_x, pca_y = -d0 * np.sin(phi0), d0 * np.cos(phi0)
    center_x = pca_x + np.sin(phi0) / kappa
    center_y = pca_y - np.cos(phi0) / kappa
    center_distance = np.hypot(center_x, center_y)
    if center_distance <= 0:
        raise FitError("trajectory center at origin")

    along = (radius * radius - trajectory_radius**2 + center_distance**2) / (2.0 * center_distance)
    height_squared = radius * radius - along * along
    if height_squared < -1e-7:
        raise FitError("trajectory does not intersect layer")
    height = np.sqrt(max(0.0, height_squared))
    base_x = along * center_x / center_distance
    base_y = along * center_y / center_distance
    perpendicular_x, perpendicular_y = -center_y / center_distance, center_x / center_distance
    candidates = (
        (base_x + height * perpendicular_x, base_y + height * perpendicular_y),
        (base_x - height * perpendicular_x, base_y - height * perpendicular_y),
    )
    pca_angle = np.arctan2(pca_y - center_y, pca_x - center_x)
    best = None
    for hit_x, hit_y in candidates:
        angle = np.arctan2(hit_y - center_y, hit_x - center_x)
        path = -wrap_angle(angle - pca_angle) / kappa
        if path < -1e-8:
            path += 2.0 * np.pi / abs(kappa)
        candidate = (path, np.arctan2(hit_y, hit_x), z0 + path * np.sinh(eta))
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None or not np.isfinite(best).all():
        raise FitError("no outward intersection")
    return np.array(best[1:])


def _jacobian(state: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    base = predict_at_radius(state, radius)
    steps = np.array([2e-6, 2e-5, 2e-5, 2e-4, 2e-3])
    jacobian = np.empty((2, 5))
    for index, step in enumerate(steps):
        plus, minus = state.copy(), state.copy()
        plus[index] += step
        minus[index] -= step
        high = predict_at_radius(plus, radius)
        low = predict_at_radius(minus, radius)
        difference = high - low
        difference[0] = wrap_angle(difference[0])
        jacobian[:, index] = difference / (2.0 * step)
    return base, jacobian


def iterated_ekf_fit(
    hits: np.ndarray,
    seed: np.ndarray | None = None,
    passes: int = 3,
    sigma_rphi_cm: float = 0.015,
    sigma_z_cm: float = 0.05,
) -> np.ndarray:
    """Refine a seed with sequential EKF measurement updates.

    Re-linearizing from the same broad prior on each pass makes this an
    iterated EKF. A five-sigma innovation cap limits individual overlap hits
    and non-helical scattering excursions without silently dropping them.
    """
    if len(hits) < 3:
        raise FitError("at least three hits are required")
    ordered = hits[np.argsort(hits[:, 3])]
    prior = algebraic_seed(ordered) if seed is None else np.asarray(seed, dtype=float)
    state = prior.copy()
    prior_sigmas = np.array([0.08, 0.8, 0.8, 2.0, 20.0])

    for _ in range(passes):
        covariance = np.diag(prior_sigmas**2)
        # The previous pass is the new linearization point, while the broad
        # covariance preserves the information content of one traversal.
        for hit in ordered:
            measurement = np.array([np.arctan2(hit[1], hit[0]), hit[2]])
            prediction, jacobian = _jacobian(state, float(hit[3]))
            innovation = measurement - prediction
            innovation[0] = wrap_angle(innovation[0])
            sigma_phi = sigma_rphi_cm / max(float(hit[3]), 1.0)
            measurement_covariance = np.diag([sigma_phi**2, sigma_z_cm**2])
            innovation_covariance = jacobian @ covariance @ jacobian.T + measurement_covariance
            normalized = np.sqrt(max(0.0, float(innovation @ np.linalg.solve(innovation_covariance, innovation))))
            if normalized > 5.0:
                innovation *= 5.0 / normalized
            gain = np.linalg.solve(innovation_covariance, jacobian @ covariance).T
            state = state + gain @ innovation
            state[2] = wrap_angle(state[2])
            identity_minus = np.eye(5) - gain @ jacobian
            covariance = (
                identity_minus @ covariance @ identity_minus.T
                + gain @ measurement_covariance @ gain.T
            )
        if not np.isfinite(state).all() or abs(state[0]) < 1e-7:
            raise FitError("EKF diverged")
    return state


def sequential_outer_ekf_fit(
    hits: np.ndarray,
    seed_hits: int = 3,
    sigma_rphi_cm: float = 0.015,
    sigma_z_cm: float = 0.05,
    process_noise_scale: float = 0.0,
) -> np.ndarray:
    """Seed on inner measurements, then update only with subsequent hits.

    Unlike :func:`iterated_ekf_fit`, no measurement used by the seed is fed
    to the filter again. ``process_noise_scale`` optionally inflates the
    perigee-state covariance with radial travel; this is only an effective
    scattering model because the CSV has no material map.
    """
    if len(hits) < seed_hits:
        raise FitError(f"at least {seed_hits} hits are required")
    ordered = hits[np.argsort(hits[:, 3])]
    state = algebraic_seed(ordered[:seed_hits])
    covariance = np.diag(np.array([0.10, 1.0, 1.0, 3.0, 30.0]) ** 2)
    previous_radius = float(ordered[seed_hits - 1, 3])

    for hit in ordered[seed_hits:]:
        radius = float(hit[3])
        radial_step = max(0.0, radius - previous_radius)
        if process_noise_scale > 0:
            # Effective uncertainty growth in [c, eta, phi, d0, dz]. It does
            # not pretend to replace layer-by-layer material propagation.
            base_q = np.array([2e-5, 3e-5, 4e-5, 2e-3, 2e-3])
            covariance += np.diag((base_q * process_noise_scale * np.sqrt(radial_step)) ** 2)
        measurement = np.array([np.arctan2(hit[1], hit[0]), hit[2]])
        prediction, jacobian = _jacobian(state, radius)
        innovation = measurement - prediction
        innovation[0] = wrap_angle(innovation[0])
        sigma_phi = sigma_rphi_cm / max(radius, 1.0)
        measurement_covariance = np.diag([sigma_phi**2, sigma_z_cm**2])
        innovation_covariance = jacobian @ covariance @ jacobian.T + measurement_covariance
        gain = np.linalg.solve(innovation_covariance, jacobian @ covariance).T
        state = state + gain @ innovation
        state[2] = wrap_angle(state[2])
        identity_minus = np.eye(5) - gain @ jacobian
        covariance = (
            identity_minus @ covariance @ identity_minus.T
            + gain @ measurement_covariance @ gain.T
        )
        previous_radius = radius
        if not np.isfinite(state).all() or abs(state[0]) < 1e-7:
            raise FitError("sequential EKF diverged")
    return state

