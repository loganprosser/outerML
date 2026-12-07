"""reproduction of the holistic final row: row 0 of out/bf_test_fin_n500.npz vs row 0 of box/out/box_test_fin.npz (itself checked against kf-holistic final, max diff 0) and vs the stored kf-holistic hol_A_final.npz row"""
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
b = np.load("../box/out/box_test_fin.npz", allow_pickle=True)
n = len(d["evt"])
for c in (0, 1):
    a, r = d[f"res{c}"][:, 0], b[f"res{c}"][:n, 0]
    ok = np.isfinite(a).all(1) & np.isfinite(r).all(1)
    print(f"coll {c}: muons compared {ok.sum()} of {n}, max |diff| per param (c, eta, phi, d0, z0):", np.abs(a - r)[ok].max(0), "NaN pattern equal:", np.array_equal(np.isfinite(a).all(1), np.isfinite(r).all(1)))
h = np.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-holistic/hol_A_final.npz")
fi = list(h["rows"]).index("P2 pre-kink 0.08 at 8cm")
for c in (0, 1):
    ref, a = h["res"][:n, c, fi], d[f"res{c}"][:, 0]
    ok = np.isfinite(ref).all(1) & np.isfinite(a).all(1) & (d["evt"] < 10_000_000)
    print(f"stored kf-holistic final, coll {c}: compared {ok.sum()}, max |diff|", np.abs(ref - a)[ok].max(0))
