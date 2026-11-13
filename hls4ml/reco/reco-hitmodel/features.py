"""Per-candidate hit features for hits_mu.npz (kept tracks only, layout [Nk,2,6,K]): local frame, strip-grid phase and parity, class ids,
local incidence from a quick circle fit on the cluster centres (no truth), and the residual to the simhit (truth, training/diagnosis only).
Writes hmfeat.npz (mu) or hmfeat_tt.npz (tt).   Run on lnx4555 with run.sh: hls4ml/reco/reco-hitmodel/features.py [mu|tt]"""
import numpy as np
import hmlib as M

import sys
SAMPLE = sys.argv[1] if len(sys.argv) > 1 else "mu"  # mu: muon gun (hits_mu.npz), tt: ttbar PU200 (hits_tt.npz)
G = M.load_geo()
H = np.load(M.RI / f"hits_{SAMPLE}.npz")
geoall = np.load(M.HERE.parent / "l1-vs-offline/emulate/geo_mu.npz" if SAMPLE == "mu" else M.HERE / "geo_tt.npz")["geo"]
OUT = M.HERE / ("hmfeat.npz" if SAMPLE == "mu" else f"hmfeat_{SAMPLE}.npz")
keep = (~np.isnan(H["cand"][:, 0, :, 0, 0])).sum(1) >= 3
cand, cov, sim, ncand, merged = (H[k][keep] for k in ("cand", "cov", "sim", "ncand", "merged"))
geo = geoall[keep]
Nk = len(cand)
ok = ~np.isnan(cand[..., 0])
det = geo[..., 0]
idx = {int(d): i for i, d in enumerate(G["detId"])}
row = np.full(det.shape, -1, int)
row[ok] = [idx[int(d)] for d in det[ok]]
Pc = cand[ok].astype(np.float64)
r = row[ok]
L = M.to_local(G, r, Pc)
px, py = G["pitchx"][r], G["pitchy"][r]
mx = (L[:, 0] - G["lx0"][r]) / px
my = (L[:, 1] - G["ly0"][r]) / py
frac = mx % 1
mtype = np.where(G["nrows"][r] == 1016, 0, np.where(G["ncols"][r] == 32, 1, 2))  # 0 2S, 1 PS macro-pixel (p) sensor, 2 PS strip (s) sensor
# per-module phase of the half-strip grid (circular mean of 2*pi*2*frac): the Lorentz half-drift shift, no truth needed
ang = 2 * np.pi * 2 * frac
mods, inv = np.unique(r, return_inverse=True)
cs = np.zeros((len(mods), 2))
np.add.at(cs[:, 0], inv, np.cos(ang)); np.add.at(cs[:, 1], inv, np.sin(ang))
ph = (np.arctan2(cs[:, 1], cs[:, 0]) / (2 * np.pi) / 2)[inv]  # in strips, in (-0.25, 0.25]
conc = (np.hypot(cs[:, 0], cs[:, 1]) / np.bincount(inv))[inv]  # 1 = all hits on the grid
odd, s_pred = M.parity(G, r, frac)  # 1: cluster centre on a strip centre (odd width), 0: on a strip boundary (even width)
# the shift formula against the measured grid phase (mod half a pitch): should agree to float precision for every module
dphase = ((s_pred - ph + 0.25) % 0.5) - 0.25
print("drift-shift formula vs measured grid phase: |diff| (pitches) median %.4f, 99.9%% %.4f, max %.4f; hits with |diff| > 0.02: %.5f" % (
    np.median(np.abs(dphase)), np.percentile(np.abs(dphase), 99.9), np.abs(dphase).max(), (np.abs(dphase) > 0.02).mean()))
print("module phase concentration: min %.4f, fraction of hits with conc<0.99: %.4f" % (conc.min(), (conc < 0.99).mean()))
# local incidence from a circle + z-line fit on the first candidates (lower and upper): what the FPGA could have before the fit
first = np.where(ok[:, :, :, 0:1], cand[:, :, :, 0, :], np.nan).astype(np.float64).reshape(Nk, 12, 3)
tan_x = np.full(cand.shape[:-1], np.nan); tan_y = tan_x.copy()
rows_local = np.stack([G[c] for c in M.COLS[5:14]], -1).reshape(-1, 3, 3)
allc = cand.astype(np.float64)
for t in range(Nk):
    p = first[t]; m = ~np.isnan(p[:, 0]); p = p[m]
    if len(p) < 3:
        continue
    p = p[np.argsort(np.hypot(p[:, 0], p[:, 1]))]
    a, b, c = np.linalg.lstsq(np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))]), -(p[:, :2] ** 2).sum(1), rcond=None)[0]
    xc, yc = -a / 2, -b / 2
    R = np.sqrt(max(xc * xc + yc * yc - c, 1e-6))
    ph_ = np.unwrap(np.arctan2(p[:, 1] - yc, p[:, 0] - xc))
    sgn = 1.0 if ph_[-1] >= ph_[0] else -1.0  # direction of increasing azimuth along the travel
    s = R * np.abs(ph_ - ph_[0])
    dzds = np.polyfit(s, p[:, 2], 1)[0] if len(p) > 2 else 0.0
    kk = np.argwhere(ok[t])
    X = allc[t][ok[t]]
    phh = np.arctan2(X[:, 1] - yc, X[:, 0] - xc)
    v = np.stack([-sgn * np.sin(phh), sgn * np.cos(phh), np.zeros(len(X))], 1) / np.sqrt(1 + dzds ** 2)
    v[:, 2] = dzds / np.sqrt(1 + dzds ** 2)
    out = np.einsum("nij,nj->ni", rows_local[row[t][ok[t]]], v)
    good = np.abs(out[:, 2]) > 1e-3
    for (s_, k_, j_), o, g in zip(kk, out, good):
        if g:
            tan_x[t, s_, k_, j_], tan_y[t, s_, k_, j_] = o[0] / o[2], o[1] / o[2]
# residual to the simhit in the module frame (truth: training and diagnosis only); the simhit belongs to the slot, the same for every candidate
Sl = np.full(cand.shape[:-1] + (3,), np.nan)
sm = np.broadcast_to(sim[:, :, :, None, :], cand.shape).astype(np.float64)
okS = ok & ~np.isnan(sm[..., 0])
Ls = np.full(len(r), np.nan).repeat(3).reshape(-1, 3)
okS_r = okS[ok]
Ls[okS_r] = M.to_local(G, r[okS_r], sm[ok][okS_r])
def fill(v, dtype=float, nan=np.nan):
    o = np.full(cand.shape[:-1], nan, dtype=dtype); o[ok] = v; return o
np.savez_compressed(OUT, row=row, mtype=fill(mtype, int, -1), sub=geo[..., 1], layer=geo[..., 2], side=geo[..., 3], rod=geo[..., 4], ring=geo[..., 5],
    detId=det, lx=fill(L[:, 0]), ly=fill(L[:, 1]), mx=fill(mx), my=fill(my), frac=fill(frac), phase=fill(ph), shift=fill(s_pred), conc=fill(conc), odd=fill(odd, int, -1),
    pitchx=fill(px), dx=fill(L[:, 0] - Ls[:, 0]), dy=fill(L[:, 1] - Ls[:, 1]), dzl=fill(L[:, 2] - Ls[:, 2]), tan_x=tan_x, tan_y=tan_y,
    ncand=ncand, merged=merged, keep_index=np.flatnonzero(keep))
print("wrote", OUT, Nk, "tracks", ok.sum(), "candidates")
import collections
for nm, v in (("mtype", mtype), ("odd", odd)):
    print(nm, dict(zip(*np.unique(v, return_counts=True))))
