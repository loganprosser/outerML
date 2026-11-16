"""Data-driven module frames from ttbar PU200 reco hits: per ph2_detId, the cell axes (long u, precise v, normal n), the centre and the
extent [min, max] of the hit positions along u and v (a module is a rectangle, so the hits fill it). Only detIds that occur in hits.npz.
Run on lnx4555 from outerML: ../venv/bin/python hls4ml/reco/reco-edges/modules.py [n_events]  -> modules.npz"""
import sys
import numpy as np
import uproot
import ed

NEV = int(sys.argv[1]) if len(sys.argv) > 1 else 40
COV = ("xx", "xy", "yy", "zz", "yz", "zx")
H = ed.load()
want = np.unique(H["detId"])
with uproot.open("/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_ttbar_PU200.root") as f:
    t = f["trackingNtuple/tree"]
    print("events", t.num_entries)
    a = {b: t[b].array(library="np", entry_stop=NEV) for b in ["ph2_detId", "ph2_x", "ph2_y", "ph2_z"] + [f"ph2_{c}" for c in COV]}
det = np.concatenate(a["ph2_detId"]); xyz = np.stack([np.concatenate(a[f"ph2_{c}"]) for c in "xyz"], 1)
cov = np.stack([np.concatenate(a[f"ph2_{c}"]) for c in COV], 1)
m = np.isin(det, want)
det, xyz, cov = det[m], xyz[m], cov[m]
u, v, n, L, W = ed.frame(cov)
out = {k: [] for k in ("detId", "cen", "u", "v", "n", "ulo", "uhi", "vlo", "vhi", "nhit", "L", "W")}
for d in np.unique(det):
    k = np.flatnonzero(det == d)
    ud, vd, nd = np.median(u[k], 0), np.median(v[k], 0), np.median(n[k], 0)
    sg = np.sign(u[k] @ ud); u[k] *= sg[:, None]  # eigh signs are arbitrary
    ud = u[k].mean(0); ud /= np.linalg.norm(ud)
    pu, pv = xyz[k] @ ud, xyz[k] @ vd
    for key, val in (("detId", d), ("cen", xyz[k].mean(0)), ("u", ud), ("v", vd), ("n", nd), ("ulo", pu.min()), ("uhi", pu.max()), ("vlo", pv.min()),
                     ("vhi", pv.max()), ("nhit", len(k)), ("L", L[k].mean()), ("W", W[k].mean())):
        out[key].append(val)
np.savez_compressed(ed.HERE / "modules.npz", **{k: np.array(v) for k, v in out.items()})
print(len(want), "detIds wanted;", len(out["detId"]), "found; hits per module median", np.median(out["nhit"]), "min", np.min(out["nhit"]))
