import sys, json, numpy as np, pandas as pd, uproot
C = uproot.open("diag_cand.root")["cand"].arrays(library="pd")
C = C[(C.noTT_in == 0) & (C.noTT_out == 0)]
G = C.sort_values("algConfirm", ascending=False).groupby(["evt", "tpIdx", "module"], as_index=False).first()   # best combo
G["rho_mm"] = np.hypot(G.tpVx, G.tpVy) * 10
G["pdg"] = G.tpPdg.abs()
G["bad"] = (G.algConfirm == 0)
G["clean"] = (G.cl_in_gen == 1) & (G.cl_out_gen == 1) & (G.cl_in_tp == G.tpIdx) & (G.cl_out_tp == G.tpIdx)
out = {}
f = lambda g: dict(n=int(len(g)), window_fail=float(g.bad.mean()))
out["all_with_TT_clusters"] = f(G); out["clean"] = f(G[G.clean])
out["by_tpEvent0"] = {str(k): f(g) for k, g in G.groupby(G.tpEvent == 0)}
out["by_rho_mm"] = {str(k): f(g) for k, g in G.groupby(pd.cut(G.rho_mm, [0, .1, 1, 10, 1e4]), observed=True)}
out["by_absvz_cm"] = {str(k): f(g) for k, g in G.groupby(pd.cut(G.tpVz.abs(), [0, 2, 5, 10, 15, 30, 1e4]), observed=True)}
out["by_pdg"] = {str(k): f(g) for k, g in G.assign(p=G.pdg.where(G.pdg.isin([11, 13, 211, 321, 2212]), 0)).groupby("p")}
out["by_pt"] = {str(k): f(g) for k, g in G.groupby(pd.cut(G.tpPt, [2, 3, 5, 10, 30, 1e4]), observed=True)}
out["by_layer_clean_primary_rho<0.1mm_mu_pi"] = {k: f(g) for k, g in G[G.clean & (G.rho_mm < 0.1) & G.pdg.isin([13, 211]) & (G.tpEvent == 0)].assign(l=lambda d: np.where(d.isBarrel == 1, "B", "E") + d.layer.astype(int).astype(str)).groupby("l")}
sel = G[G.clean & (G.rho_mm < 0.1) & G.pdg.isin([13, 211]) & (G.tpEvent == 0)]
out["primary_clean_mu_pi"] = f(sel)
out["primary_clean_mu_pi_by_absvz"] = {str(k): f(g) for k, g in sel.groupby(pd.cut(sel.tpVz.abs(), [0, 2, 5, 10, 15, 30]), observed=True)}
out["primary_clean_mu_pi_by_pt"] = {str(k): f(g) for k, g in sel.groupby(pd.cut(sel.tpPt, [2, 3, 5, 10, 30, 1e4]), observed=True)}
b = G[G.bad & (G.segOK == 1)]
out["dmo_half_strips_failed_quantiles"] = {str(q): float(b.dmo_half.abs().quantile(q)) for q in (.1, .25, .5, .75, .9)}
out["dmo_sign_frac_pos"] = float((b.dmo_half > 0).mean())
json.dump(out, open("diag_explore.json", "w"), indent=1)
print(json.dumps(out, indent=0)[:6000])
