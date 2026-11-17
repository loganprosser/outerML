"""Task 1 summary: per module class assumed vs measured stub errors (val_hits.npz from validate.py) -> validate.json, validate.md, meas.json.
Residual d = (Lorentz corrected stub position) - (true helix at the module plane), along x (across strips) and v (along strips) [um].
The true helix has no scattering, so the residual contains the real multiple scattering of the muon.  Two ways to remove it:
 (M) model subtraction: Gaussian maximum likelihood of sigma_m^2 with the per-hit scattering variance vsc_i from the Highland + pre-material model (lib.jac_traj kink columns),
     |d| clipped at 4 sigma_i (5 iterations);  tracks pT >= 100 GeV.
 (R) model free: s68^2 of d in pT bins (30-200 GeV) = sigma_m^2 + a / pT^2, linear regression on 1/pT^2 (intercept = sigma_m^2 at infinite pT), pooled over the layers of a class.
Assumed: pitch/sqrt12 across (PS 28.9, 2S 26.0 um), length/sqrt12 along; pseudo-hit: sigma_u^2 + (g^2-1)/12 (pitch/2)^2.
usage: validate_summary.py [npz]"""
import json
import sys

import numpy as np

import lib as L
import common as K

T = L.T
f = np.load(L.HERE / (sys.argv[1] if len(sys.argv) > 1 else "val_hits.npz"))
det, ps_, dx, dv, pt, eta, vsc, g = f["det"], f["pseudo"], 1e4 * f["dx"], 1e4 * f["dv"], f["pt"], f["eta"], 1e8 * f["vsc"], f["g"]
t = [T[d] for d in det]
isps = np.array([x["ps"] for x in t])
barrel = np.array([x["barrel"] for x in t])
tilt = np.array([x["barrel"] and abs(x["n"][2]) > 0.02 for x in t])
layer = np.array([x["layer"] for x in t])
cls = np.where(barrel & ~tilt, "barrel flat", np.where(barrel & tilt, "barrel tilted", "disk"))
kind = np.where(isps, "PS", "2S")
PIT = np.where(isps, K.PITCH[True], K.PITCH[False]) * 1e4  # um
sa = PIT / np.sqrt(12)
sq2 = (g.astype(float) ** 2 - 1) / 12 * (PIT / 2) ** 2  # um^2, bend code quantisation of the stub's own group


def s68(e):
    return float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2) if len(e) > 30 else np.nan


def ml(d, extra, iters=6):
    """sigma_m^2 by clipped Gaussian ML with known extra variance per hit"""
    s2 = max(np.var(d) - np.mean(extra), 100.0)
    for _ in range(iters):
        v = s2 + extra
        ok = np.abs(d) < 4 * np.sqrt(v)
        # fixed point of the ML equation  sum (d^2 - v)/v^2 = 0
        a = d[ok] ** 2 - extra[ok]
        w = 1 / v[ok] ** 2
        s2 = max(float((w * a).sum() / w.sum()), 1.0)
    # bootstrap-free error: from the Fisher information of the clipped sample
    w = 1 / (s2 + extra[ok]) ** 2
    return s2, float(np.sqrt(2 / (w.sum() * 1.0))), int(ok.sum())


def regress(d, ipt2):
    """s68^2 in bins of 1/pT^2 vs 1/pT^2: intercept"""
    edges = np.quantile(ipt2, np.linspace(0, 1, 7))
    xs, ys, ws = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ipt2 >= a) & (ipt2 <= b)
        if m.sum() < 80:
            continue
        xs.append(ipt2[m].mean()), ys.append(s68(d[m]) ** 2), ws.append(m.sum())
    xs, ys, ws = map(np.array, (xs, ys, ws))
    A = np.stack([np.ones_like(xs), xs], 1)
    W = np.diag(ws)
    cov = np.linalg.inv(A.T @ W @ A)
    p = cov @ A.T @ W @ ys
    res = ys - A @ p
    return float(p[0]), float(p[1]), float(np.sqrt(max(res @ W @ res / max(len(xs) - 2, 1) / ws.sum() * cov[0, 0] * ws.sum(), 0)))


out, md = {}, []
hi = pt >= 100
md.append("Stub across-strip error per module class, pT >= 100 GeV (M) and extrapolated to infinite pT (R). Assumed = pitch/sqrt12. um.\n")
md.append("| class | n lower (pT>=100) | assumed [um] | raw rms of residual | raw s68 | (M) measured sigma | (M) +- | (R) intercept sigma | mean residual | along: assumed / measured rms [um] | pseudo (M) sigma_u, sq2 as assumed | pseudo sigma_u | fitted scale of quantisation term |")
md.append("|" + "---|" * 13)
meas = {}
for k in ("PS", "2S"):
    for c in ("barrel flat", "barrel tilted", "disk"):
        m = (kind == k) & (cls == c)
        lo, up = m & ~ps_ & hi, m & ps_ & hi
        if lo.sum() < 100:
            continue
        s2, e2, nn = ml(dx[lo], vsc[lo])
        s2u, e2u, _ = ml(dx[up], vsc[up] + sq2[up])
        s2u_nq, _, _ = ml(dx[up], vsc[up])
        # scale of the quantisation term with sigma_m fixed to the lower value
        lam = np.nan
        dd = dx[up] ** 2 - vsc[up] - s2
        ok = np.abs(dx[up]) < 4 * np.sqrt(s2 + vsc[up] + sq2[up])
        if sq2[up][ok].mean() > 0:
            lam = float(dd[ok].mean() / sq2[up][ok].mean())
        alo = m & ~ps_ & (pt >= 30)
        r0, r1, r0e = regress(dx[alo], 1 / pt[alo] ** 2)
        r = dict(n=int(lo.sum()), assumed=float(sa[lo][0]), raw_rms=float(dx[lo].std()), raw_s68=s68(dx[lo]), ml_sigma=float(np.sqrt(s2)), ml_err=float(0.5 * e2 / np.sqrt(s2)), reg_sigma=float(np.sqrt(max(r0, 0))), reg_a=r1,
                 mean=float(dx[lo].mean()), along_assumed=float(K.LEN[k == "PS"] / np.sqrt(12) * 1e4), along_rms=float(dv[lo].std()), pseudo_sigma_u=float(np.sqrt(s2u)), pseudo_sigma_u_noq=float(np.sqrt(s2u_nq)),
                 mean_sq2=float(np.sqrt(sq2[up].mean())), quant_scale=lam)
        out[f"{k}|{c}"] = r
        meas[f"{k}|{c}"] = r["ml_sigma"]
        md.append(f"| {k} {c} | {r['n']} | {r['assumed']:.1f} | {r['raw_rms']:.1f} | {r['raw_s68']:.1f} | {r['ml_sigma']:.1f} | {r['ml_err']:.1f} | {r['reg_sigma']:.1f} | {r['mean']:+.1f} | {r['along_assumed']:.0f} / {r['along_rms']:.0f} | {np.sqrt(s2u):.1f} (rms sq {r['mean_sq2']:.1f}) | {np.sqrt(s2u_nq):.1f} w/o q | {lam:.2f} |")
# per layer
md.append("\nPer layer: measured sigma across [um]\n")
md.append("| class | layer | n (pT>=100) | (M) model-subtracted | (R) extrapolated to infinite pT | measured / model scattering slope | assumed |\n|---|---|---|---|---|---|---|")
perlayer = {}
for k in ("PS", "2S"):
    for c in ("barrel flat", "barrel tilted", "disk"):
        for ly in np.unique(layer[(kind == k) & (cls == c)]):
            m = (kind == k) & (cls == c) & (layer == ly) & ~ps_ & hi
            if m.sum() < 200:
                continue
            s2, e2, _ = ml(dx[m], vsc[m])
            ma = (kind == k) & (cls == c) & (layer == ly) & ~ps_ & (pt >= 30)
            r0, r1, _ = regress(dx[ma], 1 / pt[ma] ** 2)
            pa = float(np.mean(vsc[ma] * pt[ma] ** 2))  # model slope a [um^2 GeV^2]
            perlayer[f"{k}|{c}|{int(ly)}"] = dict(n=int(m.sum()), M=float(np.sqrt(s2)), R=float(np.sqrt(max(r0, 0))), slope_meas=r1, slope_model=pa, assumed=float(sa[m][0]))
            md.append(f"| {k} {c} | {int(ly)} | {int(m.sum())} | {np.sqrt(s2):.1f} | {np.sqrt(max(r0, 0)):.1f} | {r1 / pa:.2f} | {sa[m][0]:.1f} |")
# bend code quantisation per group size
md.append("\nBend-code quantisation (pseudo-hit minus lower, M): measured extra variance vs assumed (g^2-1)/12 (pitch/2)^2, pT >= 100 GeV\n")
md.append("| kind | g | n pseudo | measured extra sigma^2 [um^2] (+-) | assumed [um^2] |\n|---|---|---|---|---|")
quant = {}
for k in ("PS", "2S"):
    mm = (kind == k) & hi
    s2l = np.mean([meas[x] ** 2 for x in meas if x.startswith(k)])
    for gg in sorted(np.unique(g[mm & ps_])):
        m = mm & ps_ & (g == gg)
        if m.sum() < 200:
            continue
        # extra variance = ML sigma_u^2 (no quantisation term) minus the lower sigma of the same classes (hit-weighted)
        cl = [(kind[i], cls[i]) for i in np.where(m)[0][:1]]
        s2u, e2u, _ = ml(dx[m], vsc[m])
        base = float(np.mean([out[f"{k}|{c}"]["ml_sigma"] ** 2 for c in ("barrel flat", "barrel tilted", "disk") if f"{k}|{c}" in out]))
        quant[f"{k}|{int(gg)}"] = dict(n=int(m.sum()), extra=s2u - base, err=e2u, assumed=float(sq2[m].mean()))
        md.append(f"| {k} | {int(gg)} | {int(m.sum())} | {s2u - base:.0f} (+-{e2u:.0f}) | {sq2[m].mean():.0f} |")
measR = {}
for k in ("PS", "2S"):
    for c in ("barrel flat", "barrel tilted", "disk"):
        ls = [v for kk, v in perlayer.items() if kk.startswith(f"{k}|{c}|")]
        if ls:
            measR[f"{k}|{c}"] = float(np.sqrt(sum(v["n"] * v["R"] ** 2 for v in ls) / sum(v["n"] for v in ls)))
            slope = sum(v["n"] * v["slope_meas"] for v in ls) / sum(v["n"] * v["slope_model"] for v in ls)
            out[f"{k}|{c}"]["R_layerweighted_sigma"] = measR[f"{k}|{c}"]
            out[f"{k}|{c}"]["scatter_slope_ratio"] = float(slope)
md.append("\nClass level (R, hit-weighted over layers) [um] / scattering slope measured / model: " + "; ".join(f"{k}: {v:.1f} / {out[k]['scatter_slope_ratio']:.2f}" for k, v in measR.items()))
json.dump(dict(per_class=out, per_layer=perlayer, quant=quant), open(L.HERE / "validate.json", "w"), indent=1)
json.dump({k: v * 1e-4 for k, v in measR.items()}, open(L.HERE / "meas.json", "w"), indent=1)  # cm
open(L.HERE / "validate.md", "w").write("\n".join(md))
print("\n".join(md))
