import json, numpy as np, pandas as pd, uproot
C = uproot.open("diag_cand.root")["cand"].arrays(library="pd")
C = C[(C.noTT_in == 0) & (C.noTT_out == 0)]
k = ["evt", "tpIdx", "module"]
C["nc"] = C.groupby(k).nCombo.transform("max")
G = C.sort_values("algConfirm", ascending=False).groupby(k, as_index=False).first()
G["bad"] = G.algConfirm == 0
G["clean"] = (G.cl_in_gen == 1) & (G.cl_out_gen == 1) & (G.cl_in_tp == G.tpIdx) & (G.cl_out_tp == G.tpIdx)
P = G[G.clean & (np.hypot(G.tpVx, G.tpVy) < 0.01) & G.tpPdg.abs().isin([13, 211]) & (G.tpEvent == 0)]
o = {"n": len(P), "fail": float(P.bad.mean())}
g = lambda d: {str(a): (int(len(b)), round(float(b.bad.mean()), 3)) for a, b in d}
o["by_nCombo_max"] = g(P.groupby(P.nc.clip(upper=4)))
o["by_in_size"] = g(P.groupby(P.in_size.clip(upper=5)))
o["by_out_size"] = g(P.groupby(P.out_size.clip(upper=5)))
o["by_size_diff"] = g(P.groupby((P.out_size - P.in_size).clip(-3, 3)))
o["by_type"] = g(P.groupby("isPS"))
o["by_abs_eta"] = g(P.groupby(pd.cut(P.tpEta.abs(), [0, .5, 1, 1.5, 2, 2.5])))
bd = P[P.bad & (P.segOK == 1)]
o["failed_dmo_strips_quantiles"] = {str(q): float(bd.dmo_half.abs().quantile(q) / 2) for q in (.1, .25, .5, .75, .9)}
o["passed_dmo_strips_abs_quantiles"] = {str(q): float(P[~P.bad].dmo_half.abs().quantile(q) / 2) for q in (.5, .9, .99)}
o["pdg13_only"] = {"n": int((P.tpPdg.abs() == 13).sum()), "fail": float(P[P.tpPdg.abs() == 13].bad.mean())}
json.dump(o, open("diag_explore2.json", "w"), indent=1); print(json.dumps(o, indent=0))
