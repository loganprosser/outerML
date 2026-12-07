"""reproduce the improved KF K4c row: bk k4c row (my port, out/bk_test_tuneB_nN.npz) vs kf-improve imp_A_main.npz row 'K4c ...' on the first N gun17 job-A muons (both collections)"""
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
h = np.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-improve/imp_A_main.npz")
ri = [i for i, r in enumerate(h["rows"]) if r.startswith("K4c")][0]
n = len(d["evt"])
assert np.array_equal(h["evt"][:n], d["evt"])
for c in (0, 1):
    a, r = d[f"res{c}"][:, 0], h["res"][:n, c, ri]
    ok = np.isfinite(a).all(1) & np.isfinite(r).all(1)
    print(f"coll {c}: compared {ok.sum()} of {n}, NaN pattern equal {np.array_equal(np.isfinite(a).all(1), np.isfinite(r).all(1))}, max |diff| (c, eta, phi, d0, z0):", np.abs(a - r)[ok].max(0))
