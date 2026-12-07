"""verifier: (a) tracks where 2 GN steps and 20 GN steps disagree by > 0.5 sigma: which one agrees with fitlib.wfit, and the 2-step error in its own sigma;
(b) d0 sign on the wide-vertex training sample; (c) which d0 cell flips W/T/L between bootstrap seeds 7 and 11"""
import json
from pathlib import Path
import numpy as np, torch
import gfs, fitlib as FL, fits as FT
import evaluate_stubs as ES
HR = ES.HR
torch.set_num_threads(8)
G = gfs.G
V = Path(__file__).resolve().parent
gfs.set_ns(gfs.ns_all())
s68 = lambda e: float(np.diff(np.percentile(e[np.isfinite(e)], [15.87, 84.13]))[0] / 2)
out = {}
for name, beam in (("g17_0", True), ("g17_1", False)):
    b, meta = gfs.load(name, "hl")
    r2 = gfs.run_fit(b, beam)
    with torch.no_grad():
        E20, S20 = [], []
        for i in range(0, len(b["h"]), 8192):
            c = G.sub(b, slice(i, min(i + 8192, len(b["h"]))))
            p, C, _, _ = gfs.plain_n(c, beam, 20)
            E20.append(gfs.errors(p, c).numpy()); S20.append(G.sigmas(p, C).numpy())
    E20, S20 = np.concatenate(E20), np.concatenate(S20)
    d = np.abs(r2["e"] - E20) / r2["sig"]
    bad = np.flatnonzero(np.nanmax(np.where(np.isfinite(d), d, 1e9), 1) > 0.5)
    rows = []
    for i in bad[:80]:
        n = int(b["mk"][i].sum())
        h = b["h"][i, :n].numpy()
        Cv = np.einsum("nij,nj,nkj->nik", b["U"][i, :n].numpy(), b["lam"][i, :n].numpy(), b["U"][i, :n].numpy()) - FT.EPS * np.eye(3)
        try:
            par, chi, ndf, sg = FL.wfit(h, Cv, FL.BS if beam else None)
            cc, eta, phi, d0, z0 = par
            ew = np.array([1e4 * (d0 + meta["d0h"][i]), 10 * (z0 - meta["z0h"][i]), 1e3 * ((phi - meta["phi"][i] + np.pi) % (2 * np.pi) - np.pi), 100 * (1 / abs(cc) / meta["pt"][i] - 1), 1e4 * (eta - meta["eta"][i])])
        except Exception:
            ew = np.full(5, np.nan)
        j = 3 if beam else 0
        rows.append(dict(pt=float(meta["pt"][i]), nst=int(n), par="pt" if beam else "d0", e2=float(r2["e"][i, j]), e20=float(E20[i, j]), ewfit=float(ew[j]), sig2=float(r2["sig"][i, j]),
                         chi2_2=float(r2["chi"][i])))
    e2w = np.array([abs(r["e2"] - r["ewfit"]) for r in rows]); e20w = np.array([abs(r["e20"] - r["ewfit"]) for r in rows])
    out[name] = dict(n_bad=int(len(bad)), n_checked=len(rows), n_20step_closer_to_wfit=int((e20w < e2w).sum()),
                     n_2step_err_gt_5sig=int(sum(abs(r["e2"]) > 5 * r["sig2"] for r in rows)), examples=rows[:12])
# (b) d0 sign on wA+wB
w = np.load(gfs.DATA / "w_1.npz"); rw = np.load(gfs.DATA / "rows_w_1_lor.npz")
out["w_1_d0_s68_used_vs_flipped_um"] = [s68(1e4 * (-rw["p"][:, 2] + w["d0h"])), s68(1e4 * (-rw["p"][:, 2] - w["d0h"]))]
out["w_1_true_d0h_s68_um"] = s68(1e4 * w["d0h"])
# (c) d0 cells, seeds 7 and 11
ctx = ES.prepare("g17", "free")
D, E, cm = ctx["D"], ctx["E"], ctx["common"]
res = {}
for seed in (7, 11, 12, 13):
    rng = np.random.default_rng(seed)
    v = {}
    for g in ES.REG:
        for bb in range(7):
            m = cm & HR.cell_mask(D, g, bb)
            dd = HR.boot(E["gigafit + Lorentz + LUT"]["d0"][m], E["official KF"]["d0"][m], rng)
            v[f"{g}|{ES.BINS[bb]}"] = (HR.verdict(dd), round(float(dd[3]), 4), round(float(dd[1]), 3), round(float(dd[2]), 3))
    res[seed] = v
out["d0_cells_vs_official"] = {k: [res[s][k] for s in res] for k in res[7] if len({res[s][k][0] for s in res}) > 1}
out["d0_counts_by_seed"] = {s: {x: sum(1 for q in res[s].values() if q[0] == x) for x in "WTL"} for s in res}
json.dump(out, open(V / "v5.json", "w"), indent=1)
print(json.dumps(out)[:6000])
