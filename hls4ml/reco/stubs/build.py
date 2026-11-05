"""Stubs from the clusters of reco-pipeline stage 1 (out/clusters_<sample>.npz).
In each module the lower-sensor cluster is paired with the cluster of the upper sensor (detId + 1) with the smallest bend. Bend = offset of
the upper cluster, along the strip-measuring direction, from where a straight line from the origin through the lower cluster crosses the
upper sensor (sensor normal and measuring direction: the smallest and middle axes of the lower cluster's error ellipse). This removes the
parallax of flat modules (sensors stacked along the module normal, not the radius: ~100-200 um for any pT), so the bend scales as 1/pT. A stub is kept if |bend| is within the window of
its (subdet, layer), and its bend is quantised to half a strip pitch (PS 100 um, 2S 90 um; module type from the long axis of the lower
cluster's error ellipse), as the L1 stub word does. Windows: from the muon gun, the 95th percentile of |bend| of the true pairs (both
clusters from the same muon) with 2 <= pT < 3 GeV, per (subdet, layer) -> windows.json: the bend of a track at the 2 GeV threshold, with
the resolution included (at high pT the bend is resolution-dominated, ~25 um, so |bend| x pT is not constant).
Writes reco-pipeline/out/stubs_<sample>.npz: per lower cluster: upper cluster (-1 if none), bend, quantised bend, pitch, kept.

Run on lnx4555 from claude_autorun/outerML/hls4ml/reco:  ../../../venv/bin/python stubs/build.py muongun [--calibrate]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reco-pipeline"))
import config as CFG  # noqa: E402

PT_LO, PT_HI, QUANTILE = 2.0, 3.0, 95.0
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def axes(f, idx):
    """sensor normal (smallest axis) and measuring direction (middle axis) of each cluster's error ellipse"""
    C = np.zeros((len(idx), 3, 3))
    c = f[idx, 3:9].astype(np.float64)
    C[:, 0, 0], C[:, 0, 1], C[:, 1, 1], C[:, 2, 2], C[:, 1, 2], C[:, 2, 0] = c.T
    C[:, 1, 0], C[:, 2, 1], C[:, 0, 2] = C[:, 0, 1], C[:, 1, 2], C[:, 2, 0]
    _, V = np.linalg.eigh(C)
    return V[:, :, 0], V[:, :, 1]


def pair(f, i, ev_off):
    """per lower cluster: index of the upper cluster of the same module and event with the smallest |bend| (-1 if none), and the bend [um]"""
    ev = np.repeat(np.arange(len(ev_off) - 1), np.diff(ev_off))
    key = ev.astype(np.int64) * (1 << 33) + i[:, 0]
    lo, up = np.flatnonzero(i[:, 3] == 1), np.flatnonzero(i[:, 3] == 0)
    up = up[np.argsort(key[up], kind="stable")]
    a, b = np.searchsorted(key[up], key[lo] + 1, "left"), np.searchsorted(key[up], key[lo] + 1, "right")
    n = b - a
    rep = np.repeat(np.arange(len(lo)), n)  # one row per (lower, candidate upper)
    cand = up[np.repeat(a, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))]
    n_lo, u_lo = axes(f, lo)
    P, Q = f[lo[rep], :3].astype(np.float64), f[cand, :3].astype(np.float64)
    nrm, u = n_lo[rep], u_lo[rep]
    E = P * ((Q * nrm).sum(1) / (P * nrm).sum(1))[:, None]  # straight line from the origin through P, on the upper sensor's plane
    sgn = np.sign(P[:, 0] * u[:, 1] - P[:, 1] * u[:, 0])  # orient u along +phi, so the bend sign follows the charge
    bend = 1e4 * ((Q - E) * u).sum(1) * sgn
    best_up, best_bend = np.full(len(lo), -1, np.int64), np.full(len(lo), np.nan)
    order = np.lexsort((np.abs(bend), rep))  # per lower cluster, smallest |bend| first
    first = order[np.r_[True, rep[order][1:] != rep[order][:-1]]]
    best_up[rep[first]], best_bend[rep[first]] = cand[first], bend[first]
    return lo, best_up, best_bend


def pitch(f, lo):
    """PS 100 um, 2S 90 um, from the long axis of the lower cluster's error ellipse (2S strips are 5 cm long, PS macro-pixels 1.5 mm)"""
    C = np.zeros((len(lo), 3, 3))
    c = f[lo, 3:9].astype(np.float64)
    C[:, 0, 0], C[:, 0, 1], C[:, 1, 1], C[:, 2, 2], C[:, 1, 2], C[:, 2, 0] = c.T
    C[:, 1, 0], C[:, 2, 1], C[:, 0, 2] = C[:, 0, 1], C[:, 1, 2], C[:, 2, 0]
    long = np.sqrt(np.clip(np.linalg.eigvalsh(C)[:, -1], 0, None))
    return np.where(long > 0.2, 90.0, 100.0)


def calibrate(f, i, lo, up, bend):
    """window per (subdet, layer): 95th percentile of |bend| over true pairs from muon-gun muons with 2 <= pT < 3 GeV"""
    T = np.load(CFG.OUT / "tracks_muongun.npz")
    C = np.load(CFG.OUT / "clusters_muongun.npz")
    ev = np.repeat(np.arange(len(C["ev_off"]) - 1), np.diff(C["ev_off"]))
    sel = (T["pt"] >= PT_LO) & (T["pt"] < PT_HI)
    fast = set(zip(T["event"][sel].tolist(), T["tp"][sel].tolist()))
    own = i[:, 4]
    true = (up >= 0) & (own[lo] >= 0) & (own[np.maximum(up, 0)] == own[lo])
    true &= np.array([(e, o) in fast for e, o in zip(ev[lo].tolist(), own[lo].tolist())])
    W = {}
    for sd, ly in sorted(set(zip(i[lo, 1].tolist(), i[lo, 2].tolist()))):
        m = true & (i[lo, 1] == sd) & (i[lo, 2] == ly)
        if m.sum() >= 50:
            W[f"{sd}_{ly}"] = float(np.percentile(np.abs(bend[m]), QUANTILE))
    (HERE / "windows.json").write_text(json.dumps(W, indent=1))
    print("windows [um] (subdet_layer):", {k: round(v) for k, v in W.items()})
    return W


def main():
    sample = sys.argv[1]
    C = np.load(CFG.OUT / f"clusters_{sample}.npz")
    f, i, ev_off = C["f"], C["i"], C["ev_off"]
    lo, up, bend = pair(f, i, ev_off)
    W = calibrate(f, i, lo, up, bend) if "--calibrate" in sys.argv else json.loads((HERE / "windows.json").read_text())
    win = np.array([W.get(f"{sd}_{ly}", np.nan) for sd, ly in zip(i[lo, 1], i[lo, 2])])
    p = pitch(f, lo)
    kept = (up >= 0) & (np.abs(bend) <= win)
    bend_q = np.round(bend / (p / 2)) * (p / 2)
    np.savez_compressed(CFG.OUT / f"stubs_{sample}.npz", lower=lo, upper=up, bend=bend, bend_q=bend_q, pitch=p, kept=kept)
    print(f"{sample}: {len(lo):,} lower clusters, with an upper partner {np.mean(up >= 0):.3f}, stubs kept {kept.sum():,} ({kept.mean():.3f})")


if __name__ == "__main__":
    main()
