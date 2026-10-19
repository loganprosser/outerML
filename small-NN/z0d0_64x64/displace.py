"""Synthetic displaced copies of real tracks, keeping their real hit noise.

Translating all hits of a track rigidly in x-y by -s*delta along c_hat (unit vector from the origin to the circle
centre, s = charge sign) gives an exact helix with pca_dxy + delta and unchanged pca_c, phi, eta, dz: the point of
closest approach slides along the same line, the direction there and the arc lengths do not change. FastFit (a
circle + line fit) is translation-equivariant, so its d0 moves by exactly delta too and its error is unchanged:
we shift FastFit's d0 instead of refitting (checked against a refit in __main__: d0 moves by delta to < 0.1 um,
c/eta/phi by < 2e-6; FastFit's z0 moves by up to ~20 um through its approximate arc-length estimate, so the z0
input of a displaced copy is slightly off; ponytail: refit FastFit if the z0 net is ever trained on these).
Unlike d0-recovery/overnight/scripts/inject_displaced.py, the multiple-scattering scatter of the real hits is kept, and it works
in the endcap (no layer-radius intersection).
"""
import numpy as np

from pipeline import build_hit_groups


def centre_dir(truth):
    """Unit vector origin -> circle centre, from (pca_c, pca_phi) in FastFit's convention."""
    s = np.where(truth[:, 0] < 0, -1.0, 1.0)
    phi_geom = np.where(s < 0, truth[:, 2] - np.pi, truth[:, 2])
    return np.stack([np.sin(phi_geom), -np.cos(phi_geom)], 1), s


def shift_hits(x_hits, truth, delta_cm):
    """x_hits [N,30] (x,y,z,r,mask per slot) in the same frame as truth's phi. Returns a shifted copy."""
    c_hat, s = centre_dir(truth)
    t = -(s * delta_cm)[:, None] * c_hat
    out = x_hits.copy()
    for g in build_hit_groups():
        ok = out[:, g["mask"]] > 0.5
        out[ok, g["x"]] += t[ok, 0]
        out[ok, g["y"]] += t[ok, 1]
        out[ok, g["r"]] = np.hypot(out[ok, g["x"]], out[ok, g["y"]])
    return out


def displace(arrays, half_width_um, seed=7):
    """Every track gets delta ~ U(-W, W): a flat d0 prior, so a net trained on it cannot lean on 'd0 is ~0'."""
    delta = np.random.default_rng(seed).uniform(-half_width_um, half_width_um, arrays["n_used"]) * 1e-4  # cm
    a = dict(arrays)
    a["x_full"] = arrays["x_full"].copy()
    a["x_full"][:, :30] = shift_hits(arrays["x_full"][:, :30], arrays["y_truth"], delta)  # canonical frame
    a["x_full"][:, 33] += delta  # FastFit d0 input
    for k in ("y_truth", "y_truth_raw", "fast_fit", "fast_fit_raw"):
        a[k] = arrays[k].copy()
        a[k][:, 3] += delta
    a["delta_um"] = delta * 1e4
    return a


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hitfeat import raw_hits
    from pipeline_full import fit_helix_xyz_pca_linearized, prepare_full_arrays
    from run_full_study import CACHE, CSV
    a = prepare_full_arrays(CSV, cache_path=CACHE)
    raw = raw_hits(CSV)
    rng = np.random.default_rng(0)
    idx = rng.choice(a["n_used"], 300, replace=False)
    delta = rng.uniform(-0.2, 0.2, len(idx))
    shifted = shift_hits(raw[idx], a["y_truth_raw"][idx], delta)  # raw frame, raw truth phi
    g = build_hit_groups()
    worst = np.zeros(5)
    for j, i in enumerate(idx):
        hits = lambda x: np.array([[x[h["x"]], x[h["y"]], x[h["z"]]] for h in g if x[h["mask"]] > 0.5], float)
        before, after = fit_helix_xyz_pca_linearized(hits(raw[i])), fit_helix_xyz_pca_linearized(hits(shifted[j]))
        d = after - before
        d[3] -= delta[j]
        d[2] = (d[2] + np.pi) % (2 * np.pi) - np.pi
        worst = np.maximum(worst, np.abs(d) / np.array([1e-4 * abs(before[0]) + 1e-9, 1e-6, 1e-6, 1e-4, 1e-4]))
    print("refit check, worst |change| in units of (1e-4 rel c, 1 urad eta, 1 urad phi, 1 um d0-delta, 1 um z0):", worst.round(3))
    assert (worst[[0, 1, 3]] < 1).all() and worst[2] < 5, "translation is not an exact d0 shift for FastFit"
