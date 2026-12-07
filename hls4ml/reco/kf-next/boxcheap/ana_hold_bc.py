"""holdout tuning (training holdout only): 1 sigma of every row relative to the converged Gaussian LM fit (boxfast bf_hold_tune2 row 0, same muons) and to the boxfast primary (tune2 row 'both/ep/tab/lut0.25 it1', same muons).
usage: ana_hold_bc.py out/bc_hold_X_n6000.npz [more npz ...]   (part A: res0 rows are GN programs; prints ratio per pT group for z0 eta pt phi)"""
import sys, json, numpy as np
import report as HR
BF = np.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/boxfast/out/bf_hold_tune2_n6000.npz", allow_pickle=True)
bsp = [json.loads(s) for s in BF["specs"]]
# row index of boxfast ep/tab/both/lut0.25 it1
k = 1
for s in bsp:
    if s["mode"] == "ep" and s["cav"] == "tab" and s["sel"] == "ps" is False:
        pass
i = 1; bfp = None
for s in bsp:
    for it in range(1, s["nit"] + 1):
        if s["mode"] == "ep" and s["cav"] == "tab" and s["sel"] == "both" and s.get("lut") == [0.25, 0.25] and not s.get("w") and it == 1: bfp = i
        i += 1
grp = ((2, 10), (10, 65), (65, 1e9), (2, 1e9))
for fn in sys.argv[1:]:
    d = np.load(fn, allow_pickle=True)
    assert np.array_equal(d["evt"], BF["evt"])
    D = {k: d[k] for k in ("pt", "eta", "phi", "d0h", "z0h")}; pt = d["pt"]
    sp = [json.loads(s) for s in d["specs"]]
    R = d["res0"]
    ok = np.isfinite(R).all((1, 2)) & np.isfinite(BF["res0"][:, :bfp + 1]).all((1, 2))
    print(fn, "muons", ok.sum(), "of", len(ok))
    E0 = HR.errs(D, BF["res0"][:, 0]); EP = HR.errs(D, BF["res0"][:, bfp])
    def line(E):
        out = []
        for lo, hi in grp:
            m = ok & (pt >= lo) & (pt < hi)
            out.append(" ".join(f"{HR.s68(E[p][m]) / HR.s68(E0[p][m]):.3f}" for p in ("z0", "eta", "pt", "phi")))
        return " | ".join(out)
    print("ratio to converged Gaussian LM (z0 eta pt phi) for pT groups", grp)
    print(f"{'boxfast primary (LM base)':40s} | " + line(EP))
    for j, s in enumerate(sp):
        E = HR.errs(D, R[:, j])
        print(f"{s['seed']:2s} {s['prog']:10s} {s.get('zmode','-'):4s} lutb={s.get('lutb', 0.25)!s:8s}{'':10s} | " + line(E))
