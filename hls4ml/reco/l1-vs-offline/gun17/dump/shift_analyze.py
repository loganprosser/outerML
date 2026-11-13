# usage: python shift_analyze.py A_dump.root B_dump.root -> results_shift.json, shift_*.png   (3a replication on CMSSW_17_0_0 / D121)
import sys, json, numpy as np, pandas as pd, uproot
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = []
for fn in sys.argv[1:]:
    f = uproot.open(fn); smp = fn[0]
    S = f["stubs"].arrays(library="pd"); S = S[S.accepted == 1]
    H = f["rechits"].arrays(["evt", "detId", "col", "lx", "ly", "size", "firstStrip", "pitchx"], library="pd")
    for side, p in ((0, "in_"), (1, "out_")):
        q = pd.DataFrame(dict(evt=S.evt, detId=S[p+"detId"], col=S[p+"col"], lx=S[p+"lx"], ly=S[p+"ly"], width=S[p+"width"], minRow=S[p+"minRow"],
                              isPS=S.isPS, isBarrel=S.isBarrel, tilted=S.tilted, layer=S.layer, ring=S.ring, pitchx=S[p+"pitchx"], side=side, smp=smp))
        out = []
        for e, qe in q.groupby("evt"):
            he = H[H.evt == e].drop(columns=["evt", "pitchx"]).rename(columns=dict(lx="hlx", ly="hly", size="hsize", firstStrip="hfirst")).sort_values("hlx")
            m = pd.merge_asof(qe.sort_values("lx"), he, left_on="lx", right_on="hlx", by=["detId", "col"], direction="nearest")
            out.append(m)
        rows.append(pd.concat(out))
M = pd.concat(rows, ignore_index=True)
M["has"] = M.hlx.notna()
M["dx_um"] = (M.lx - M.hlx) * 1e4; M["dx_pitch"] = (M.lx - M.hlx) / M.pitchx; M["dy_um"] = (M.ly - M.hly) * 1e4
M["type"] = np.where(M.isPS == 1, np.where(M.side == 0, "PS-P(inner)", "PS-S(outer)"), np.where(M.side == 0, "2S-inner", "2S-outer"))
M["same_cluster"] = M.has & (M.hfirst == M.minRow) & (M.hsize == M.width)
def summ(g):
    h = g[g.has]
    return dict(n=int(len(g)), frac_with_hit=float(g.has.mean()), median_dx_um=float(h.dx_um.median()), mean_dx_um=float(h.dx_um.mean()), std_dx_um=float(h.dx_um.std()),
                p16_um=float(h.dx_um.quantile(.1587)), p84_um=float(h.dx_um.quantile(.8413)), median_dx_pitch=float(h.dx_pitch.median()),
                frac_abs_dx_lt_1um=float((h.dx_um.abs() < 1).mean()), frac_same_firstStrip_width=float(g.same_cluster.mean()), median_dy_um=float(h.dy_um.median()))
R = {"samples": sorted(M.smp.unique().tolist()), "n_stub_clusters": int(len(M)), "convention": "dx = stub cluster local x - offline rechit local x (nearest in local x on same sensor and same column); local x along the strip pitch direction"}
R["all_by_type"] = {t: summ(g) for t, g in M.groupby("type")}
R["barrel_by_type_layer_tilt"] = {f"{t}|L{int(l)}|{'tilted' if ti else 'flat'}": summ(g) for (t, l, ti), g in M[M.isBarrel == 1].groupby(["type", "layer", "tilted"])}
R["endcap_by_type_disk"] = {f"{t}|D{int(l)}": summ(g) for (t, l), g in M[M.isBarrel == 0].groupby(["type", "layer"])}
R["endcap_all_by_type"] = {t: summ(g) for t, g in M[M.isBarrel == 0].groupby("type")}
R["barrel_all_by_type"] = {t: summ(g) for t, g in M[M.isBarrel == 1].groupby("type")}
R["by_sample"] = {s: {t: summ(g) for t, g in gg.groupby("type")} for s, gg in M.groupby("smp")}
h = M[M.has]
R["unmatched"] = dict(no_hit_same_sensor_col=int((~M.has).sum()), nearest_farther_than_half_strip=int((h.dx_pitch.abs() >= .5).sum()), stub_width_dist={int(k): int(v) for k, v in M.width.value_counts().sort_index().items()})
json.dump(R, open("results_shift.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for t, g in M[(M.isBarrel == 1) & M.has].groupby("type"):
    e = g.groupby(["layer", "tilted"]).dx_um.median().reset_index(); ax[0].plot(range(len(e)), e.dx_um, "o-", label=t); ax[0].set_xticks(range(len(e))); ax[0].set_xticklabels([f"L{int(l)}{'t' if ti else 'f'}" for l, ti in zip(e.layer, e.tilted)], fontsize=6)
ax[0].set_ylabel("median (stub - hit) local x [um]"); ax[0].set_title("barrel"); ax[0].legend(fontsize=7)
for t, g in M[(M.isBarrel == 0) & M.has].groupby("type"):
    e = g.groupby("layer").dx_um.median(); ax[1].plot(e.index, e.values, "o-", label=t)
ax[1].set_xlabel("disk"); ax[1].set_title("endcap"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("shift_median_per_layer.png", dpi=110)
for k in ("all_by_type", "barrel_by_type_layer_tilt", "endcap_by_type_disk"):
    print(k)
    for a, v in R[k].items(): print(" ", a, v["n"], round(v["median_dx_um"], 2), round(v["p16_um"], 1), round(v["p84_um"], 1), round(v["frac_abs_dx_lt_1um"], 3), round(v["frac_with_hit"], 4), round(v["frac_same_firstStrip_width"], 4))
print(R["unmatched"])
