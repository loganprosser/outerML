"""B validation: truth inside the box intersection, widths, residual spread of the intersection centre vs each hit's own, by subdet/type/class.
Run from outerML: PYTHONPATH=hls4ml/reco/reco-edges ../venv/bin/python hls4ml/reco/reco-edges/validate_b.py"""
import json
import numpy as np
import ed

H = ed.load()
G = dict(np.load(ed.HERE / "pairs_geo.npz", allow_pickle=True))
B = dict(np.load(ed.HERE / "pairs_box.npz"))
p = B["p"]
I, J = G["I"][p], G["J"][p]
cls = G["cls"][p]; coarse = G["coarse"][p]
U, V, N, LL, WW = ed.frame(H["cov"][I])
Lj = ed.frame(H["cov"][J])[3]
atrue = ((H["sim"][I] - H["reco"][I]) * U).sum(1)
lo, hi, aj, beta = B["lo"], B["hi"], B["aj"], B["beta"]
empty = hi < lo
w = np.where(empty, np.nan, hi - lo)
sd = np.where(H["subdet"][I] == 5, "barrel", "endcap"); typ = np.where(LL > 1, "2S", "PS")
s68 = lambda v: float(np.diff(np.percentile(v, [15.87, 84.13]))[0] / 2)
out = {}
print("columns: pairs | empty | truth in own cell i | truth in cell j* | truth in box (of non-empty) | width median [cm] (p16,p84) | width/L median | 1sigma resid [cm]: hit i, hit j mapped, Gaussian mean, box centre (rms in brackets)")
sel_all = {"all pairs": np.ones(len(p), bool), "coarse-class (|Du|/L > |Dv|/W)": coarse, "precise-class": ~coarse}
for sname, sel in sel_all.items():
    for sdn in ("barrel", "endcap"):
        for tn in ("2S", "PS"):
            m = sel & (sd == sdn) & (typ == tn)
            if m.sum() < 20: continue
            ne = m & ~empty
            inbox = (atrue >= lo - 0) & (atrue <= hi)
            ini = np.abs(atrue) <= LL / 2
            # cell j, truth: a_true maps to c_j; use aj: truth inside cell j <=> |atrue - aj| <= Lj/(2|beta|); skipped, box test covers it
            sg_i, sg_j = LL / np.sqrt(12), Lj / np.sqrt(12)
            sj = sg_j / np.maximum(np.abs(beta), 1e-6)  # cell j's sigma in hit i's coordinate
            gm = np.where(np.isnan(aj), 0.0, np.nan_to_num(aj) * sg_i ** 2 / (sg_i ** 2 + sj ** 2))  # inverse-variance mean of (0, a_j)
            ctr = (lo + hi) / 2
            r = dict(pairs=int(m.sum()), empty=float(empty[m].mean()), in_cell_i=float(ini[m].mean()), in_box=float(inbox[ne].mean()),
                     w_med=float(np.median(w[ne])), w_p16=float(np.percentile(w[ne], 16)), w_p84=float(np.percentile(w[ne], 84)),
                     w_over_L=float(np.median(w[ne] / LL[ne])),
                     s_i=s68(-atrue[ne]), rms_i=float(np.sqrt(np.mean(atrue[ne] ** 2))),
                     s_j=s68((np.nan_to_num(aj[ne]) - atrue[ne])), s_gauss=s68(gm[ne] - atrue[ne]), rms_gauss=float(np.sqrt(np.mean((gm[ne] - atrue[ne]) ** 2))), s_box=s68(ctr[ne] - atrue[ne]), rms_box=float(np.sqrt(np.mean((ctr[ne] - atrue[ne]) ** 2))))
            out[f"{sname} | {sdn}/{tn}"] = r
            print(f"{sname:34s} {sdn:6s} {tn}: n={r['pairs']:6d} empty {r['empty']:.3f} in_i {r['in_cell_i']:.3f} in_box {r['in_box']:.3f} | w {r['w_med']:.3f} ({r['w_p16']:.3f},{r['w_p84']:.3f}) w/L {r['w_over_L']:.3f} | s68 i {r['s_i']:.3f} j {r['s_j']:.3f} gauss {r['s_gauss']:.3f} box {r['s_box']:.3f} | rms i {r['rms_i']:.3f} gauss {r['rms_gauss']:.3f} box {r['rms_box']:.3f}")
json.dump(out, open(ed.HERE / "validate_b.json", "w"), indent=1)

# pulls: does the per-pair box width predict the error of the centre? (vs the Gaussian's single sigma)
print("\nrms of (centre - truth) in bins of box width w [cm]; predicted sigma_box = rms of w/sqrt12 in the bin; Gaussian sigma = 1/sqrt(1/si^2+1/sj'^2)")
sj = (Lj / np.sqrt(12)) / np.maximum(np.abs(beta), 1e-6); si = LL / np.sqrt(12)
sg = 1 / np.sqrt(1 / si ** 2 + 1 / sj ** 2)
ctr = (lo + hi) / 2
for tn in ("2S", "PS"):
    edges = [0, .1, .25, .5, 1, 2, 3, 4, 6] if tn == "2S" else [0, .03, .06, .09, .12, .15]
    for sdn in ("barrel", "endcap"):
        base = (typ == tn) & (sd == sdn) & ~empty
        print(tn, sdn)
        for a, b in zip(edges[:-1], edges[1:]):
            m = base & (w >= a) & (w < b)
            if m.sum() < 15: continue
            print("   w in [%.2f,%.2f) n=%5d  rms resid %.3f | pred box %.3f | pred Gaussian %.3f | truth in box %.3f" % (
                a, b, m.sum(), np.sqrt(np.mean((ctr[m] - atrue[m]) ** 2)), np.sqrt(np.mean((w[m] / np.sqrt(12)) ** 2)), np.sqrt(np.mean(sg[m] ** 2)),
                np.mean((atrue[m] >= lo[m]) & (atrue[m] <= hi[m]))))
