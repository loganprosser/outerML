# usage: python diag_analyze.py diag_cand.root l1v_100.root  -> diag_results.json, diag_*.png
import sys, json, numpy as np, pandas as pd, uproot
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = uproot.open(sys.argv[1])["cand"].arrays(library="pd")
S = uproot.open(sys.argv[2])["stubs"].arrays(["evt", "in_detId", "genuine", "tpIdx"], library="pd")
C["module"] = C.module & ~3
S = S[S.genuine == 1]; S["module"] = S.in_detId & ~3
base = set(zip(S.evt, S.module, S.tpIdx))                      # the 3b success definition
C["base_ok"] = [(e, m, t) in base for e, m, t in zip(C.evt, C.module, C.tpIdx)]
bins = [2, 3, 5, 10, 30, 65, 100, 1e9]; lab = ["2-3", "3-5", "5-10", "10-30", "30-65", "65-100", ">=100"]

# ---- per combo category (mutually exclusive, first match wins). cat names follow the coordinator's list
def cat(r):
    if r.noTT_in == 1 or r.noTT_out == 1:
        return "5_width>4(no TT cluster)" if (r.in_size > 4 or r.out_size > 4) else "6_other(no TT cluster, width<=4)"
    if r.exactStub == 1:
        if r.exGenuine == 1 and r.exTp == r.tpIdx: return "0_ok"
        if r.exGenuine == 1: return "3_genuine_stub_other_TP"
        return "2_stub_on_TP_clusters_not_genuine"
    if r.nShare > 0:
        if r.shGenSameTP > 0: return "0_ok"
        if r.shGenOtherTP > 0: return "3_genuine_stub_other_TP"
        return "2_stub_on_TP_clusters_not_genuine"
    if r.segOK == 0: return "4b_z-segment_mismatch"
    if r.algConfirm == 0: return "4_|bend-offset|_outside_window"
    return "6_other(pair passes algorithm, cluster in no stub)"
rank = {"0_ok": 0, "2_stub_on_TP_clusters_not_genuine": 1, "3_genuine_stub_other_TP": 2, "6_other(pair passes algorithm, cluster in no stub)": 3,
        "4_|bend-offset|_outside_window": 4, "4b_z-segment_mismatch": 5, "5_width>4(no TT cluster)": 6, "6_other(no TT cluster, width<=4)": 7}
C["cat"] = [cat(r) for r in C.itertuples()]
C["rk"] = C.cat.map(rank)
G = C.sort_values("rk").groupby(["evt", "tpIdx", "module"], as_index=False).first()      # best combo per pair
G["base_ok"] = G.base_ok | C.groupby(["evt", "tpIdx", "module"]).base_ok.max().reindex(pd.MultiIndex.from_frame(G[["evt", "tpIdx", "module"]])).values
G["any_overlap"] = C.assign(o=(C.exactStub == 1) | (C.nShare > 0)).groupby(["evt", "tpIdx", "module"]).o.max().reindex(pd.MultiIndex.from_frame(G[["evt", "tpIdx", "module"]])).values
# a pair counts as failed by the 3b definition; category of failures from the best combo (a base_ok pair whose best combo cat != ok is a 'cluster-level mismatch')
G["fail"] = ~G.base_ok
G["pbin"] = pd.cut(G.tpPt, bins, labels=lab, right=False)
G["type"] = np.where(G.isPS == 1, "PS", "2S")
G["rho"] = np.hypot(G.tpVx, G.tpVy)
G["primary_mu_pi"] = (G.tpEvent == 0) & (G.rho < 0.1) & (G.tpPdg.abs().isin([13, 211]))
R = {"n_pairs": len(G), "eff_3b_definition": float(G.base_ok.mean()), "n_failed": int(G.fail.sum())}
F = G[G.fail]
R["failure_categories"] = {k: dict(n=int(v), frac_of_failed=float(v / len(F))) for k, v in F.cat.value_counts().items()}
R["failure_categories_of_all_pairs"] = {k: float(v / len(G)) for k, v in F.cat.value_counts().items()}
R["fail_with_no_stub_on_module_at_all(1)"] = dict(n=int((F.nStubsModule == 0).sum()), frac_of_failed=float((F.nStubsModule == 0).mean()))
R["cat_x_nostub_on_module"] = {k: int((g.nStubsModule == 0).sum()) for k, g in F.groupby("cat")}
R["base_ok_but_best_combo_not_ok"] = int(((~G.fail) & (G.cat != "0_ok")).sum())
R["by_pt_failure_fraction_of_pairs"] = {p: {k: float(v) for k, v in (g[g.fail].cat.value_counts() / len(g)).items()} for p, g in G.groupby("pbin", observed=True)}
# window diagnostics: for category 4 how far outside, and does it relate to production z
w = F[F.cat == "4_|bend-offset|_outside_window"]
R["cat4_detail"] = dict(n=int(len(w)), median_abs_dmo_strips=float(w.dmo_half.abs().median() / 2) if len(w) else None,
                       median_abs_vz_cm_cat4=float(w.tpVz.abs().median()) if len(w) else None, median_abs_vz_cm_ok=float(G[G.base_ok].tpVz.abs().median()),
                       median_rho_mm_cat4=float(w.rho.median() * 10) if len(w) else None, median_rho_mm_ok=float(G[G.base_ok].rho.median() * 10),
                       frac_cat4_eventNonzero=float((w.tpEvent != 0).mean()) if len(w) else None, by_layer={k: int(v) for k, v in w.assign(l=np.where(w.isBarrel == 1, "B", "E") + w.layer.astype(int).astype(str)).l.value_counts().items()})
# ---- efficiency variants
def eff(g):
    return dict(n=int(len(g)), base=float(g.base_ok.mean()), overlap_any_stub=float(g.any_overlap.mean()),
                loose=float((g.base_ok | (g.any_overlap & (g.exUnknown == 1))).mean()) if len(g) else None)
def table(sel):
    return {p: eff(g) for p, g in sel.groupby("pbin", observed=True)}
R["eff_all"] = eff(G); R["eff_all_by_pt"] = table(G)
R["(a)_overlap_any_stub"] = {"all": float(G.any_overlap.mean()), "by_pt": {p: float(g.any_overlap.mean()) for p, g in G.groupby("pbin", observed=True)}}
R["(b)_primary_mu_pi"] = {"all": eff(G[G.primary_mu_pi]), "by_pt": table(G[G.primary_mu_pi])}
R["(b2)_primary_mu_pi_barrel_eta<0.9"] = {"all": eff(G[G.primary_mu_pi & (G.isBarrel == 1) & (G.tpEta.abs() < 0.9)])}
R["(c)_by_type"] = {t: {"all": eff(g), "by_pt": table(g)} for t, g in G.groupby("type")}
R["(c2)_primary_mu_pi_by_type"] = {t: eff(g) for t, g in G[G.primary_mu_pi].groupby("type")}
# ---- truth tightening
R["truth_tightening"] = {
    "assigned_dominant_TP(as_used)": eff(G),
    "both_hits_dominant_frac>0.5": eff(G[(G.in_frac > 0.5) & (G.out_frac > 0.5)]),
    "both_hits_pure_frac==1": eff(G[(G.in_frac > 0.999) & (G.out_frac > 0.999)]),
    "both_TT_clusters_genuine_same_TP(cluster-assoc)": eff(G[(G.cl_in_gen == 1) & (G.cl_out_gen == 1) & (G.cl_in_tp == G.tpIdx) & (G.cl_out_tp == G.tpIdx)]),
    "pure + primary_mu_pi": eff(G[(G.in_frac > 0.999) & (G.out_frac > 0.999) & G.primary_mu_pi]),
    "pure + cluster-genuine + primary_mu_pi": eff(G[(G.cl_in_gen == 1) & (G.cl_out_gen == 1) & (G.cl_in_tp == G.tpIdx) & (G.cl_out_tp == G.tpIdx) & G.primary_mu_pi])}
R["tp_class_frac_of_pairs"] = dict(primary_mu_pi=float(G.primary_mu_pi.mean()), tpEvent0=float((G.tpEvent == 0).mean()))
# ---- fate of the TT-cluster-genuine pairs (clean sample): where do they fail?
Q = G[(G.cl_in_gen == 1) & (G.cl_out_gen == 1) & (G.cl_in_tp == G.tpIdx) & (G.cl_out_tp == G.tpIdx)]
R["clean_cluster_genuine_pairs"] = dict(n=int(len(Q)), eff=float(Q.base_ok.mean()), failure_categories={k: int(v) for k, v in Q[Q.fail].cat.value_counts().items()},
                                          algConfirm_frac=float((Q.algConfirm == 1).mean()), segOK_frac=float((Q.segOK == 1).mean()))
json.dump(R, open("diag_results.json", "w"), indent=1, default=float)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
order = list(rank)[1:]
for k in order:
    y = [(g.fail & (g.cat == k)).mean() for p, g in G.groupby("pbin", observed=True)]
    ax[0].plot(range(len(y)), y, "o-", label=k)
ax[0].set_xticks(range(len(lab))); ax[0].set_xticklabels(lab); ax[0].set_xlabel("TP pT [GeV]"); ax[0].set_ylabel("fraction of all TP-matched module pairs failing in category"); ax[0].legend(fontsize=6); ax[0].set_yscale("log")
for nm, sel in (("all", G), ("primary mu/pi", G[G.primary_mu_pi]), ("PS", G[G.type == "PS"]), ("2S", G[G.type == "2S"]), ("any overlap", G)):
    col = "any_overlap" if nm == "any overlap" else "base_ok"
    y = [g[col].mean() for p, g in sel.groupby("pbin", observed=True)]; ax[1].plot(range(len(y)), y, "o-", label=nm)
ax[1].set_xticks(range(len(lab))); ax[1].set_xticklabels(lab); ax[1].set_ylim(0.5, 1.02); ax[1].set_xlabel("TP pT [GeV]"); ax[1].set_ylabel("efficiency"); ax[1].legend()
plt.tight_layout(); plt.savefig("diag_categories_eff.png", dpi=110)
print(json.dumps({k: R[k] for k in ["n_pairs", "eff_3b_definition", "n_failed", "failure_categories", "fail_with_no_stub_on_module_at_all(1)", "cat_x_nostub_on_module", "base_ok_but_best_combo_not_ok", "cat4_detail", "(a)_overlap_any_stub", "(b)_primary_mu_pi", "(c2)_primary_mu_pi_by_type", "truth_tightening", "clean_cluster_genuine_pairs"]}, indent=1)[:7000])
