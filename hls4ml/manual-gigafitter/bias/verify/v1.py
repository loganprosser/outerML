"""independent verification of study D (scratch). Run: cd bias && bash run.sh verify/v1.py"""
import glob, json, math
from pathlib import Path
import numpy as np, torch
import gf as G
import field as FL
import fixed_fit as FF
HERE = Path(__file__).resolve().parent.parent
M = HERE.parent
PAR = ("d0", "z0", "phi", "pt", "eta")
SET = {t: "test_prompt" if t == "z0" else "test_disp" for t in PAR}
def s68(x):
    x = x[np.isfinite(x)]; p = np.percentile(x, [15.87, 84.13]); return float((p[1] - p[0]) / 2)
def sw(x): return np.diff(np.percentile(x, [15.87, 84.13], axis=-1), axis=0)[0] / 2
med = lambda x: float(np.median(x))
R = {}
# 1) plain fit recomputed + parity with stored arrays and the runs
for ds in ("test_disp", "test_prompt"):
    b, meta = G.load(M / "data" / f"{ds}.npz", torch.device("cpu"))
    out = []
    with torch.no_grad():
        for i in range(0, len(b["h"]), 4096):
            c = G.sub(b, slice(i, i + 4096)); out.append(G.errors(G.plain(c)[0], c))
    e = torch.cat(out).numpy()
    fr = np.load(HERE / "data" / f"fit_{ds}_reco.npz")
    R[f"plain_recomputed_vs_stored_{ds}"] = [float(np.nanmax(np.abs(e[:, j] - fr["e"][:, j])) / s68(e[:, j])) for j in range(5)]
    R[f"n_{ds}"] = len(e)
    R[f"mirror_frac_{ds}"] = float(meta["mirror"].mean())
    np.save(HERE / "verify" / f"plain_{ds}.npy", e)
# 2) NN3 per-track: r0 + test_nn3_k == test_e of run k
for t in PAR:
    r0 = np.load(M / "runs" / f"0_{t}_16x16_lr0.003_s1.npz")["test_e"].astype(np.float64)
    fs = sorted(glob.glob(str(M / "runs" / f"3_{t}_16x16_lr0.003_s*.npz")))
    d = []
    for f in fs:
        z = np.load(f); d.append(float(np.nanmax(np.abs(r0 + z["test_nn3"] - z["test_e"])) / s68(r0)))
        j = json.load(open(f[:-4] + ".json"))
    R[f"nn3_{t}_seeds"] = [Path(f).stem for f in fs]
    R[f"nn3_{t}_r0_plus_corr_vs_test_e_max_over_s68"] = d
    R[f"nn3_{t}_json_target_cfg"] = (j["target"], j["cfg"], j["hidden"], j["n_train"])
# 3) half B, rows, shares
N = 12126
perm = np.random.default_rng(11).permutation(N)
B = np.zeros(N, bool); B[perm[N // 2:]] = True
K = G.K_FF
trr = np.load(HERE / "data" / "fit_train_disp_reco.npz")
tok = trr["ok"] & np.isfinite(trr["e"]).all(1)
teta = np.abs(np.arcsinh(trr["p"][:, 4]))
R["train_fit_rows"] = int(len(trr["e"]))
def lut_eta(j, x):
    ed = np.quantile(teta[tok], np.linspace(0, 1, 21)[1:-1])
    k = np.digitize(teta[tok], ed); tab = np.array([np.median(trr["e"][tok, j][k == i]) for i in range(20)])
    return tab[np.digitize(x, ed)]
tabl = {}
rng = np.random.default_rng(123)
for t in PAR:
    j = PAR.index(t); ds = SET[t]
    fr, fx = np.load(HERE / "data" / f"fit_{ds}_reco.npz"), np.load(HERE / "data" / f"fix_{ds}_reco.npz")
    r0 = np.load(M / "runs" / f"0_{t}_16x16_lr0.003_s1.npz")["test_e"].astype(np.float64)
    nn = np.stack([np.load(f)["test_nn3"].astype(np.float64) for f in sorted(glob.glob(str(M / "runs" / f"3_{t}_16x16_lr0.003_s*.npz")))])
    E = dict(plain=fr["e"][:, j], removal=fr["e_rm"][:, j], fix=fx["e_fix"][:, j], fixrm=fx["e_fixrm"][:, j], fixE=fx["e_fixE"][:, j], last=fx["e_last"][:, j],
             lut=fr["e"][:, j] - lut_eta(j, np.abs(np.arcsinh(fr["p"][:, 4]))), nn3=r0 + nn.mean(0))
    fin = np.all([np.isfinite(v) for v in E.values()], 0)
    hv = B & fin
    ix = rng.integers(0, hv.sum(), (1000, hv.sum()))
    bsp, bsn = sw(E["plain"][hv][ix]), sw(E["nn3"][hv][ix])
    row = {}
    for k, v in E.items():
        sp, sn = s68(E["plain"][hv]) - s68(v[hv]), s68(E["plain"][hv]) - s68(E["nn3"][hv])
        sh = (bsp - sw(v[hv][ix])) / (bsp - bsn)
        spa = (s68(E["plain"][fin]) - s68(v[fin])) / (s68(E["plain"][fin]) - s68(E["nn3"][fin]))
        A = ~B & fin
        spA = (s68(E["plain"][A]) - s68(v[A])) / (s68(E["plain"][A]) - s68(E["nn3"][A]))
        row[k] = dict(s68B=s68(v[hv]), s68all=s68(v[fin]), medB=med(v[hv]), share=sp / sn, ci=[float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))], share_all=spa, share_halfA=spA,
                      boot_frac_beats_nn3=float((sw(v[hv][ix]) < bsn).mean()))
    R[f"rows_{t}"] = dict(nB=int(hv.sum()), nall=int(fin.sum()), rows=row)
    # curvature-odd medians (d0, phi), all regions
    d = np.load(M / "data" / f"{ds}.npz")
    c, eta = d["c_t"], d["eta"]
    if t in ("d0", "phi"):
        fs = np.load(HERE / "data" / f"fit_{ds}_sim.npz")["e"][:, j]
        fxs = np.load(HERE / "data" / f"fix_{ds}_sim.npz")["e_fix"][:, j]
        reg = dict(all=eta >= 0, lt06=eta < .6, b06_16=(eta >= .6) & (eta < 1.6), gt16=eta > 1.6)
        R[f"codd_{t}_{ds}"] = {g: {nm: [med(v[m & (c < -0.043) & np.isfinite(v)]), med(v[m & (c > 0.043) & np.isfinite(v)]), int((m & (np.abs(c) > .043)).sum())]
                                    for nm, v in (("reco_plain", E["plain"]), ("sim_plain", fs), ("reco_fix", E["fix"]), ("sim_fix", fxs), ("nn3_corr", nn.mean(0)))} for g, m in reg.items()}
# 4) leakage: truth overlap train (all rows) / hold vs test
tr = np.load(M / "data" / "train_disp.npz"); te = np.load(M / "data" / "test_disp.npz"); ho = np.load(M / "data" / "hold_disp.npz")
key = lambda z: set(map(tuple, np.round(np.stack([z["pt"], z["eta"]], 1), 9)))
kt = key(te)
R["overlap_train_test_pt_eta"] = len(key(tr) & kt); R["overlap_hold_test"] = len(key(ho) & kt)
n0 = 43658
R["train_tile"] = dict(nrows=len(tr["pt"]), copy1_equals_copy0_pt=bool(np.array_equal(tr["pt"][:n0], tr["pt"][n0:2 * n0])), n_unique_pt_first=len(np.unique(tr["pt"][:n0])),
                       mirror_frac_first=float(tr["mirror"][:n0].mean()))
# 5) synthetic theorem check: exact transport in kappa(s) = kappa0 (1 + beta(|z|)) (pure Bz(z)), no noise; plain vs fixed fit
coef = FL.load_table(); tab = FL.tables(coef)
S = np.load(HERE / "data" / "test_disp_sim.npz")
b = {k: torch.tensor(S[k], dtype=torch.float64) for k in ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
p, s = FL.true_helix(b)
mk = b["mk"] > 0
s = torch.where(mk, s, torch.zeros_like(s))
nq = 4000
u = torch.linspace(0, 1, nq + 1, dtype=torch.float64)
k0, f0, dd, z0, tl = (p[:, i:i + 1] for i in range(5))
pts = []
for h_ in range(6):
    sn = s[:, h_:h_ + 1] * u  # [B, nq+1]
    z = z0 + tl * sn
    beta = torch.tensor(FL.beta_poly(coef, z.numpy()))
    kap = k0 * (1 + beta)
    ds = torch.diff(sn, dim=1)
    phi = f0 + torch.cat([torch.zeros_like(sn[:, :1]), torch.cumsum(0.5 * (kap[:, 1:] + kap[:, :-1]) * ds, 1)], 1)
    x = dd * torch.sin(f0) + (0.5 * (torch.cos(phi[:, 1:]) + torch.cos(phi[:, :-1])) * ds).sum(1, keepdim=True)
    y = -dd * torch.cos(f0) + (0.5 * (torch.sin(phi[:, 1:]) + torch.sin(phi[:, :-1])) * ds).sum(1, keepdim=True)
    pts.append(torch.cat([x, y, z[:, -1:]], 1))
hs = torch.stack(pts, 1) * mk[..., None]
bb = dict(b); bb["h"] = torch.where(mk[..., None], hs, b["h"])
bb = G.prep(bb)
# truth-helix check: zero field -> hits reproduce G.helix at s
P0 = G.helix(p, s)[0]
R["synthetic_beta0_check_um"] = None
with torch.no_grad():
    ep = G.errors(G.plain(bb)[0], bb).numpy()
    ef = G.errors(FF.fit_fix(bb, tab, "fix"), bb).numpy()
    tab0 = FL.tables(np.zeros(3))
    e0rm = G.errors(FF.fit_fix(G.prep({k: torch.tensor(np.load(M / "data" / "test_disp.npz")[k], dtype=torch.float64) for k in ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}), tab0, "fixrm"),
                    b).numpy()
eta = S["eta"]
EB = [(0, .6), (.6, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4)]
ok = np.isfinite(ep).all(1) & np.isfinite(ef).all(1)
R["synthetic_pt_median_by_abseta"] = dict(bins=EB, plain=[med(ep[ok & (eta >= lo) & (eta < hi), 3]) for lo, hi in EB], fix=[med(ef[ok & (eta >= lo) & (eta < hi), 3]) for lo, hi in EB])
R["synthetic_s68"] = dict(plain=[s68(ep[ok, j]) for j in range(5)], fix=[s68(ef[ok, j]) for j in range(5)])
fw = ok & (eta > 1.6); c = S["c_t"]
R["synthetic_codd_fwd"] = dict(d0_plain=[med(ep[fw & (c < -.05), 0]), med(ep[fw & (c > .05), 0])], d0_fix=[med(ef[fw & (c < -.05), 0]), med(ef[fw & (c > .05), 0])],
                               phi_plain=[med(ep[fw & (c < -.05), 2]), med(ep[fw & (c > .05), 2])], phi_fix=[med(ef[fw & (c < -.05), 2]), med(ef[fw & (c > .05), 2])])
fr = np.load(HERE / "data" / "fit_test_disp_reco.npz")
R["fixrm_beta0_vs_removal_max_over_s68"] = [float(np.nanmax(np.abs(e0rm[:, j] - fr["e_rm"][:, j])) / s68(fr["e_rm"][:, j])) for j in range(5)]
json.dump(R, open(HERE / "verify" / "v1.json", "w"), indent=1, default=float)
print("done")
