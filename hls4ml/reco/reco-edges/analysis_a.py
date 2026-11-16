"""A: along which axis is the neighbouring module offset? Module frames and midrange centres from ttbar hits (modules.npz). For each pair
(kept hit on module A, extra hit on module B, same layer/disk): D = centre_B - centre_A projected on A's long axis u and precise axis v,
normalised to A's extent along that axis (Lmod = uhi - ulo, Wmod = vhi - vlo). Adjacent along the coarse axis if |D_u|/Lmod > |D_v|/Wmod.
Also reports the true-crossing separation (simhits) and the overlap strip of the two module rectangles along u.
Run from outerML: PYTHONPATH=hls4ml/reco/reco-edges ../venv/bin/python hls4ml/reco/reco-edges/analysis_a.py"""
import json
import numpy as np
import ed

H = ed.load()
M = dict(np.load(ed.HERE / "modules.npz"))
idx = {d: k for k, d in enumerate(M["detId"])}
mid = M["cen"] + (((M["ulo"] + M["uhi"]) / 2 - (M["cen"] * M["u"]).sum(1))[:, None] * M["u"]) + (((M["vlo"] + M["vhi"]) / 2 - (M["cen"] * M["v"]).sum(1))[:, None] * M["v"])
I, J = ed.pairs(H)
a = np.array([idx[d] for d in H["detId"][I]]); b = np.array([idx[d] for d in H["detId"][J]])
D = mid[b] - mid[a]
Du, Dv, Dn = (D * M["u"][a]).sum(1), (D * M["v"][a]).sum(1), (D * M["n"][a]).sum(1)
# hit centres are quantised (2S: two cell rows along u), so the module extent = range of centres + one cell
Lm, Wm = M["uhi"][a] - M["ulo"][a] + M["L"][a], M["vhi"][a] - M["vlo"][a] + M["W"][a]
typ = np.where(M["L"][a] > 1, "2S", "PS"); sd = np.where(H["subdet"][I] == 5, "barrel", "endcap")
nu, nv = np.abs(Du) / Lm, np.abs(Dv) / Wm
coarse = nu > nv
cls = np.where((nu > .5) & (nv <= .5), "coarse only", np.where((nu <= .5) & (nv > .5), "precise only", np.where((nu > .5) & (nv > .5), "diagonal", "neither (<0.5 both)")))
# overlap of the two module rectangles along u (B's extent projected on A's u axis; B's u axis is ~parallel, check)
par = np.abs((M["u"][a] * M["u"][b]).sum(1))
print("pairs", len(I), "|u_A . u_B| percentiles 1,50:", np.percentile(par, [1, 50]).round(3))
out = {"n_pairs": int(len(I))}
print("%-8s %-4s %7s | %-24s | %9s %9s %9s %9s" % ("subdet", "type", "pairs", "adjacent coarse/precise", "Lmod", "Wmod", "med|Du|", "med|Dv|"))
for sdn in ("barrel", "endcap", "all"):
    for tn in ("2S", "PS", "all"):
        m = ((sd == sdn) if sdn != "all" else np.ones(len(I), bool)) & ((typ == tn) if tn != "all" else True)
        if m.sum() == 0: continue
        r = dict(pairs=int(m.sum()), coarse=float(coarse[m].mean()), precise=float(1 - coarse[m].mean()), Lmod=float(np.median(Lm[m])), Wmod=float(np.median(Wm[m])),
                 med_Du=float(np.median(np.abs(Du[m]))), med_Dv=float(np.median(np.abs(Dv[m]))))
        out[f"{sdn}/{tn}"] = r
        print("%-8s %-4s %7d | %10.3f %10.3f      | %9.2f %9.2f %9.2f %9.2f" % (sdn, tn, m.sum(), r["coarse"], r["precise"], r["Lmod"], r["Wmod"], r["med_Du"], r["med_Dv"]))
print("class fractions (nu = |Du|/Lmod_true, nv = |Dv|/Wmod_true, threshold 0.5):")
for sdn in ("barrel", "endcap"):
    for tn in ("2S", "PS"):
        m = (sd == sdn) & (typ == tn)
        print(" ", sdn, tn, int(m.sum()), {c: round(float((cls[m] == c).mean()), 3) for c in ("coarse only", "precise only", "diagonal", "neither (<0.5 both)")})
        out[f"class {sdn}/{tn}"] = {c: float((cls[m] == c).mean()) for c in ("coarse only", "precise only", "diagonal", "neither (<0.5 both)")}
print("per layer/disk (barrel layer 1-6, endcap disk 1-5):")
for sdn, code in (("barrel", 5), ("endcap", 4)):
    for ly in np.unique(H["layer"][I][H["subdet"][I] == code]):
        m = (H["subdet"][I] == code) & (H["layer"][I] == ly)
        print(" ", sdn, ly, "pairs", int(m.sum()), dict(zip(*np.unique(typ[m], return_counts=True))), "coarse %.3f" % coarse[m].mean(),
              "med|Du|/Lmod %.2f med|Dv|/Wmod %.2f med|Dn| %.2f cm" % (np.median(nu[m]), np.median(nv[m]), np.median(np.abs(Dn[m]))))
print("histogram of |Du|/Lmod (0..1.5 step .25) and |Dv|/Wmod, by subdet/type")
for sdn in ("barrel", "endcap"):
    for tn in ("2S", "PS"):
        m = (sd == sdn) & (typ == tn)
        e = [0, .1, .25, .5, .75, .9, 1.1, 1.5, 9]
        print(" ", sdn, tn, "Du/L", np.histogram(nu[m], e)[0].tolist(), "Dv/W", np.histogram(nv[m], e)[0].tolist())
np.savez_compressed(ed.HERE / "pairs_geo.npz", I=I, J=J, Du=Du, Dv=Dv, Dn=Dn, Lm=Lm, Wm=Wm, coarse=coarse, cls=cls)
json.dump(out, open(ed.HERE / "analysis_a.json", "w"), indent=1)
