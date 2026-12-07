"""parity E (from the verifier's v4): 2 Gauss-Newton steps vs converged (20 steps) on ALL gun17 muons (Lorentz hits): estimate differences in predicted sigma, where they sit in pT, and the effect on the all-|eta| 1 sigma per pT bin"""
import json
from pathlib import Path
import numpy as np, torch
import gfs
torch.set_num_threads(8)
G = gfs.G
V = Path(__file__).resolve().parent
gfs.set_ns(gfs.ns_all())
out = {}
PTE = [2, 5, 10, 30, 65, 100, 135, np.inf]
s68 = lambda e: float(np.diff(np.percentile(e[np.isfinite(e)], [15.87, 84.13]))[0] / 2)
for name, beam in (("g17_0", True), ("g17_1", False)):
    b, meta = gfs.load(name, "hl")
    o = out[name] = {}
    o["first2000_pt_range"] = [float(meta["pt"][:2000].min()), float(meta["pt"][:2000].max())]
    r2 = gfs.run_fit(b, beam)
    E20, S20, P20 = [], [], []
    with torch.no_grad():
        for i in range(0, len(b["h"]), 8192):
            c = G.sub(b, slice(i, min(i + 8192, len(b["h"]))))
            p, C, _, _ = gfs.plain_n(c, beam, 20)
            E20.append(gfs.errors(p, c).numpy()); S20.append(G.sigmas(p, C).numpy())
    E20, S20 = np.concatenate(E20), np.concatenate(S20)
    d = np.abs(r2["e"] - E20) / S20  # report order d0, z0, phi, pt, eta
    pt = meta["pt"]
    pars = ["d0", "z0", "phi", "pt", "eta"]
    o["n"] = len(pt)
    o["p99_max_in_sigma"] = {p: [float(np.nanpercentile(d[:, j], 99)), float(np.nanmax(d[:, j]))] for j, p in enumerate(pars)}
    o["n_gt_0.5_sigma"] = {p: int((d[:, j] > 0.5).sum()) for j, p in enumerate(pars)}
    o["n_gt_0.17_sigma"] = {p: int((d[:, j] > 0.17).sum()) for j, p in enumerate(pars)}
    big = np.nanmax(d, 1) > 0.5
    o["pt_of_tracks_gt_0.5_sigma"] = np.percentile(pt[big], [0, 50, 100]).tolist() if big.any() else None
    o["nst_of_tracks_gt_0.5_sigma"] = np.unique(meta["nst"][big], return_counts=True)[1].tolist() if big.any() else None
    use = ["z0", "phi", "pt", "eta"] if beam else ["d0"]
    o["s68_2step_vs_20step_all_eta"] = {p: [[round(s68(r2["e"][(pt >= PTE[k]) & (pt < PTE[k + 1]), pars.index(p)]), 5), round(s68(E20[(pt >= PTE[k]) & (pt < PTE[k + 1]), pars.index(p)]), 5)] for k in range(7)] for p in use}
    o["max_rel_sigma_diff"] = {p: float(np.nanmax(np.abs(r2["sig"][:, j] - S20[:, j]) / S20[:, j])) for j, p in enumerate(pars)}
    bad2 = np.nanmax(d[:, [1, 2, 3, 4] if beam else [0]], 1) > 0.5
    o["n_gt_0.5_sigma_any_parameter"] = int(bad2.sum())
    o["n_gt_0.5_sigma_by_pT_bin"] = [int((bad2 & (pt >= PTE[k]) & (pt < PTE[k + 1])).sum()) for k in range(7)]
    o["n_tracks_by_pT_bin"] = [int(((pt >= PTE[k]) & (pt < PTE[k + 1])).sum()) for k in range(7)]
    o["n_2step_error_gt_5_own_sigma_where_diverged"] = int((np.abs(r2["e"][bad2][:, [3] if beam else [0]]) > 5 * r2["sig"][bad2][:, [3] if beam else [0]]).any(1).sum())
    o["n_nonfinite_chi2"] = int((~np.isfinite(r2["chi"])).sum())
    o["chi2_median_of_diverged"] = float(np.median(r2["chi"][bad2])) if bad2.any() else None
    o["chi2_median_all"] = float(np.median(r2["chi"]))
    print(name, json.dumps(o), flush=True)
json.dump(out, open(V / "parity_full.json", "w"), indent=1)
