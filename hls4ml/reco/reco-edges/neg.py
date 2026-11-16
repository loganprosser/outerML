"""D: negative information. For a kept hit on module A, every neighbouring module B of the same subdet/layer/side whose rectangle overlaps A's
(data-driven rectangles from modules.npz) gives an overlap strip along A's long axis. If the hit's cell reaches into a strip and the track has no
simhit/reco hit on B, the crossing is outside the strip: the allowed interval shrinks. Validation with the simhit truth.
Writes neg.npz (allowed interval [lo, hi] along u per kept row, a-coordinates from the hit).
Run from outerML: PYTHONPATH=hls4ml/reco/reco-edges ../venv/bin/python hls4ml/reco/reco-edges/neg.py"""
import numpy as np
from scipy.spatial import cKDTree
import ed

H = ed.load()
M = dict(np.load(ed.HERE / "modules.npz"))
idx = {d: k for k, d in enumerate(M["detId"])}
mid = M["cen"] + (((M["ulo"] + M["uhi"]) / 2 - (M["cen"] * M["u"]).sum(1))[:, None] * M["u"]) + (((M["vlo"] + M["vhi"]) / 2 - (M["cen"] * M["v"]).sum(1))[:, None] * M["v"])
Lm, Wm = M["uhi"] - M["ulo"] + M["L"], M["vhi"] - M["vlo"] + M["W"]
ok = ~np.isnan(H["reco"][:, 0])
mrow = np.array([idx[d] for d in H["detId"]])
# group id per module
key = {}
for r in range(len(mrow)):
    key.setdefault(mrow[r], (H["subdet"][r], H["layer"][r], H["side"][r]))
grp = {}
for m, k in key.items():
    grp.setdefault(k, []).append(m)
nbr = {}
for k, ms in grp.items():
    ms = np.array(ms)
    tr = cKDTree(mid[ms])
    for a, lst in zip(ms, tr.query_ball_point(mid[ms], 14.0)):
        nbr[a] = [int(ms[b]) for b in lst if ms[b] != a]
# detIds hit by each track
det_of = {}
for r in range(len(H["trk"])):
    det_of.setdefault(int(H["trk"][r]), set()).add(int(mrow[r]))
KEPT = np.flatnonzero((H["kind"] == 0) & ok)
U, V, N, LL, WW = ed.frame(np.nan_to_num(H["cov"], nan=1e-8))
lo, hi = -LL[KEPT] / 2, LL[KEPT] / 2
touched = np.zeros(len(KEPT), bool); fired_touch = np.zeros(len(KEPT), bool)
rec = []  # (kept index, fired, strip lo, strip hi, truth a) for validation
for n, r in enumerate(KEPT):
    A = mrow[r]
    h, u, v = H["reco"][r], U[r], V[r]
    allowed_lo, allowed_hi = lo[n], hi[n]
    for B in nbr[A]:
        # B's rectangle in A's frame: along u, centre +- Lm_B/2; along v the hit must lie inside B's width
        if abs((h - mid[B]) @ M["v"][B]) > Wm[B] / 2:
            continue
        cb = (mid[B] - h) @ u  # B's centre in a-coordinates (hit at 0)
        s0, s1 = max(lo[n], cb - Lm[B] / 2), min(hi[n], cb + Lm[B] / 2)
        if s1 <= s0:
            continue
        fired = B in det_of[int(H["trk"][r])]
        atrue = (H["sim"][r] - h) @ u
        rec.append((n, fired, s0, s1, atrue, LL[r]))
        touched[n] = True
        if fired:
            fired_touch[n] = True
            continue
        if s0 <= allowed_lo + 1e-6:
            allowed_lo = max(allowed_lo, s1)
        elif s1 >= allowed_hi - 1e-6:
            allowed_hi = min(allowed_hi, s0)
    lo[n], hi[n] = allowed_lo, allowed_hi
rec = np.array(rec, dtype=float)
np.savez_compressed(ed.HERE / "neg.npz", rows=KEPT, lo=lo, hi=hi, touched=touched)
typ = np.where(LL[KEPT] > 1, "2S", "PS"); sd = np.where(H["subdet"][KEPT] == 5, "barrel", "endcap")
n_, f_, s0, s1, at, L = rec.T
print("kept hits", len(KEPT))
shrunk = (hi - lo) < LL[KEPT] - 1e-6
for tn in ("2S", "PS"):
    for sdn in ("barrel", "endcap"):
        m = (typ == tn) & (sd == sdn)
        rr = (typ[n_.astype(int)] == tn) & (sd[n_.astype(int)] == sdn)
        nf, ff = rr & (f_ == 0), rr & (f_ == 1)
        print(f"{sdn:6s} {tn}: kept hits {m.sum():6d}; cell reaches a neighbour strip (any) {touched[m].mean():.3f}; negative info applied (cell shrinks) {shrunk[m].mean():.3f}; "
              f"mean cell shrink when applied {np.mean(1 - (hi - lo)[m & shrunk] / LL[KEPT][m & shrunk]) if (m & shrunk).any() else 0:.3f}")
        print(f"    strip rows: neighbour fired {ff.sum()}: truth inside strip {np.mean((at[ff] >= s0[ff]) & (at[ff] <= s1[ff])):.3f} | not fired {nf.sum()}: truth inside strip {np.mean((at[nf] >= s0[nf]) & (at[nf] <= s1[nf])):.4f}; "
              f"median strip width not-fired {np.median((s1 - s0)[nf]) if nf.any() else 0:.3f} cm, cell L {np.median(L[rr]):.2f}")
