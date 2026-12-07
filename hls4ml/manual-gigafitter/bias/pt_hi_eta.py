"""bias study: median pT error at 2.0 <= |eta| < 2.4 by fitted-pT group and by true-pT group, test_disp, all 12,126 tracks: plain, fixed fit, plain + NN3 (seed mean) -> pt_hi_eta.json"""
import glob, json
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parent.parent
d = np.load(M / "data" / "test_disp.npz"); fr = np.load(Path(__file__).resolve().parent / "data" / "fit_test_disp_reco.npz"); fx = np.load(Path(__file__).resolve().parent / "data" / "fix_test_disp_reco.npz")
nn = np.mean([np.load(f)["test_nn3"] for f in sorted(glob.glob(str(M / "runs" / "3_pt_16x16_lr0.003_s*.npz")))], 0)
ptf = 0.003 * 3.811 / np.abs(fr["p"][:, 0])
m = (d["eta"] >= 2.0) & (d["eta"] < 2.4) & np.isfinite(fr["e"]).all(1)
out = {}
for lo, hi in [(0, 10), (10, 30), (30, 65), (65, 1e9)]:
    q = m & (ptf >= lo) & (ptf < hi)
    out[f"fitted_pT_{lo}-{hi}"] = dict(n=int(q.sum()), plain=float(np.median(fr["e"][q, 3])), fix=float(np.median(fx["e_fix"][q, 3])), nn3_correction=float(np.median(nn[q])), plain_plus_nn3=float(np.median(fr["e"][q, 3] + nn[q])))
for lo, hi in [(0, 10), (10, 30), (30, 65), (65, 1e9)]:
    q = m & (d["pt"] >= lo) & (d["pt"] < hi)
    out[f"true_pT_{lo}-{hi}"] = dict(n=int(q.sum()), plain=float(np.median(fr["e"][q, 3])), fix=float(np.median(fx["e_fix"][q, 3])), nn3_correction=float(np.median(nn[q])), plain_plus_nn3=float(np.median(fr["e"][q, 3] + nn[q])))
json.dump(out, open("pt_hi_eta.json", "w"), indent=1); print(json.dumps(out, indent=1))
