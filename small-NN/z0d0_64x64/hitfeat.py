"""Hit-derived features for the d0 net (the 'hits through FastFit-like algebra' option), per track:
  res1..res6 : signed distance of each hit from FastFit's circle [um] (0 for a missing hit)
  d0/c of three 3-hit sub-fits: hits (first, middle, last), (first three), (last three) [um, 1/GeV]
  n_hits
All rotation-invariant, so the phi frame does not matter. Computed from the UNROTATED CSV hits read exactly as
FastFit reads them (float32 -> float64): d0 is a micron-level difference of metre-scale numbers, and the float32
canonical rotation alone moves it by up to ~4 um. Cached in results/hitfeat_cache.npz.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import HIT_COLS, build_hit_groups
from pipeline_full import fit_helix_xyz_pca_linearized

HERE = Path(__file__).resolve().parent
CACHE = HERE / "results" / "hitfeat_cache.npz"
NAMES = [f"res{k}" for k in range(1, 7)] + ["d0_fml", "c_fml", "d0_123", "c_123", "d0_last3", "c_last3", "n_hits"]


def _circle(xy):
    """Kasa circle (same algebra as FastFit): centre, radius."""
    A = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
    a, b, c = np.linalg.lstsq(A, -(xy ** 2).sum(1), rcond=None)[0]
    xc, yc = -a / 2, -b / 2
    return xc, yc, np.sqrt(max(xc ** 2 + yc ** 2 - c, 1e-12))


def raw_hits(csv, min_hits=3):
    """Hit block of the fittable rows, unrotated, as prepare_full_arrays/FastFit see it."""
    x = pd.read_csv(csv)[HIT_COLS].to_numpy(dtype=np.float32)
    masks = np.stack([x[:, g["mask"]] for g in build_hit_groups()], axis=1)
    return x[(masks > 0.5).sum(axis=1) >= min_hits]


def compute(x_hits):
    """x_hits: [N, 30] raw hit block (x, y, z, r, mask per slot)."""
    groups = build_hit_groups()
    out = np.zeros((len(x_hits), len(NAMES)), np.float32)
    for i, row in enumerate(x_hits):
        hits = np.array([[row[g["x"]], row[g["y"]], row[g["z"]]] for g in groups if row[g["mask"]] > 0.5], dtype=float)
        slots = [k for k, g in enumerate(groups) if row[g["mask"]] > 0.5]
        n = len(hits)
        out[i, -1] = n
        if n < 3:
            continue
        xc, yc, R = _circle(hits[:, :2])
        for k, h in zip(slots, hits):
            out[i, k] = 1e4 * (np.hypot(h[0] - xc, h[1] - yc) - R)
        for j, idx in enumerate(([0, n // 2, n - 1], [0, 1, 2], [n - 3, n - 2, n - 1])):
            try:
                p = fit_helix_xyz_pca_linearized(hits[idx])
                out[i, 6 + 2 * j], out[i, 7 + 2 * j] = 1e4 * p[3], p[0]
            except ValueError:  # collinear triplet
                pass
    return out


def load_features(csv, n_rows):
    if CACHE.exists():
        f = np.load(CACHE)["features"]
        if len(f) == n_rows:
            return f
    f = compute(raw_hits(csv))
    assert len(f) == n_rows
    np.savez_compressed(CACHE, features=f, names=np.array(NAMES))
    return f


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE.parent))
    from pipeline_full import prepare_full_arrays
    from run_full_study import CACHE as FF_CACHE, CSV
    a = prepare_full_arrays(CSV, cache_path=FF_CACHE)
    CACHE.unlink(missing_ok=True)
    f = load_features(CSV, a["n_used"])
    # sanity: triplet sub-fit on a 3-hit track must equal FastFit itself
    three = f[:, -1] == 3
    assert np.allclose(f[three, 6], 1e4 * a["fast_fit_raw"][three, 3], atol=1e-3), "3-hit sub-fit != FastFit"
    print("features", f.shape, "3-hit check ok;", {n: float(np.round(np.median(np.abs(f[:, k])), 2)) for k, n in enumerate(NAMES)})
