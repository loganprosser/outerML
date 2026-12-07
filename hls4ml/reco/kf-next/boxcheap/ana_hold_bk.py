"""holdout tuning of part B: 1 sigma of every row relative to the K4c row (row 0 of the same file), and boxfast rows (converged Gaussian LM, boxfast primary; same muons) relative to K4c, z0 eta pt phi for pT groups.
usage: ana_hold_bk.py out/bk_hold_X_n6000.npz"""
import sys, json, numpy as np
import report as HR
BF = np.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-next/boxfast/out/bf_hold_tune2_n6000.npz", allow_pickle=True)
i = 1; bfp = None
for s in [json.loads(x) for x in BF["specs"]]:
    for it in range(1, s["nit"] + 1):
        if s["mode"] == "ep" and s["cav"] == "tab" and s["sel"] == "both" and s.get("lut") == [0.25, 0.25] and not s.get("w") and it == 1: bfp = i
        i += 1
grp = ((2, 10), (10, 65), (65, 1e9), (2, 1e9))
d = np.load(sys.argv[1], allow_pickle=True)
assert np.array_equal(d["evt"], BF["evt"])
D = {k: d[k] for k in ("pt", "eta", "phi", "d0h", "z0h")}; pt = d["pt"]
sp = [json.loads(s) for s in d["specs"]]
R = d["res0"]
ok = np.isfinite(R).all((1, 2)) & np.isfinite(BF["res0"][:, :bfp + 1]).all((1, 2))
print(sys.argv[1], "muons", ok.sum())
E0 = HR.errs(D, R[:, 0])
def line(E):
    return " | ".join(" ".join(f"{HR.s68(E[p][ok & (pt >= lo) & (pt < hi)]) / HR.s68(E0[p][ok & (pt >= lo) & (pt < hi)]):.3f}" for p in ("z0", "eta", "pt", "phi")) for lo, hi in grp)
print("ratio to K4c (z0 eta pt phi) for pT groups", grp)
print(f"{'holistic Gaussian LM':40s} | " + line(HR.errs(D, BF["res0"][:, 0])))
print(f"{'boxfast primary (LM base)':40s} | " + line(HR.errs(D, BF["res0"][:, bfp])))
for j, s in enumerate(sp):
    print(f"{s['mode']:7s} {s.get('fuse', '-'):7s} lutb={s.get('lutb', 0.25)!s:8s}{'':14s} | " + line(HR.errs(D, R[:, j])))
