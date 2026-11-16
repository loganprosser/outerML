"""Shared helpers for reco-edges: per-hit cell frame, and the pair list (kept hit + same-layer other-module extra)."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load():
    return dict(np.load(HERE / "hits.npz"))


def frame(cov6):
    """cov6 [n,6] (xx xy yy zz yz zx) -> long axis u, precise axis v, normal n [n,3]; cell lengths L (long), W (precise) [cm] = sqrt(12) sigma."""
    xx, xy, yy, zz, yz, zx = cov6.T
    C = np.stack([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]).transpose(2, 0, 1)
    lam, U = np.linalg.eigh(C)
    s = np.sqrt(12 * np.maximum(lam, 0))
    return U[:, :, 2], U[:, :, 1], U[:, :, 0], s[:, 2], s[:, 1]


def pairs(H):
    """index arrays (i kept, j extra) into H's rows: same track+slot, cat 0 extra with a reco hit, kept has a reco hit"""
    ok = ~np.isnan(H["reco"][:, 0])
    kept = {}
    for r in np.flatnonzero((H["kind"] == 0) & ok):
        kept[(H["trk"][r], H["slot"][r])] = r
    I, J = [], []
    for r in np.flatnonzero((H["kind"] == 1) & (H["cat"] == 0) & ok):
        i = kept.get((H["trk"][r], H["slot"][r]))
        if i is not None:
            I.append(i), J.append(r)
    return np.array(I), np.array(J)
