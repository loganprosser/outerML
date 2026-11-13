# usage: python analyze.py l1v_100.root  -> results.json + PNGs in cwd
import sys, json, numpy as np, pandas as pd, uproot
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fn = sys.argv[1]; f = uproot.open(fn); R = {}
B_T = 3.8112  # T, only used to derive the TP phi at the beam-line PCA from z0_helix (see notes)

S = f["stubs"].arrays(library="pd"); S = S[S.accepted == 1].reset_index(drop=True)
H = f["rechits"].arrays(["evt","detId","col","lx","ly","size","firstStrip","tpIdx","isPS","isLower","isBarrel","layer","pitchx","pitchy"], library="pd")
TP = f["tps"].arrays(library="pd"); T = f["tracks"].arrays(library="pd")
R["n"] = dict(events=int(S.evt.nunique()), stubs=len(S), rechits=len(H), tps=len(TP), tracks_prompt=int((T.coll==0).sum()), tracks_ext=int((T.coll==1).sum()))

def stype(isps, side):  # side 0=inner(lower) 1=outer(upper)
    return np.where(isps == 1, np.where(side == 0, "PS-P(inner)", "PS-S(outer)"), np.where(side == 0, "2S-inner", "2S-outer"))

# ---------------- 3a stub cluster vs nearest offline rechit on same sensor (same column), nearest in local x
rows = []
for side, p in ((0, "in_"), (1, "out_")):
    q = pd.DataFrame(dict(evt=S.evt, detId=S[p+"detId"], col=S[p+"col"], lx=S[p+"lx"], ly=S[p+"ly"], width=S[p+"width"],
                          minRow=S[p+"minRow"], isPS=S.isPS, isBarrel=S.isBarrel, genuine=S[p+"genuine"], pitchx=S[p+"pitchx"],
                          pitchy=S[p+"pitchy"], side=side, sid=np.arange(len(S))))
    out = []
    for e, qe in q.groupby("evt"):
        he = H[H.evt == e][["detId","col","lx","ly","size","firstStrip","pitchx"]].rename(columns=dict(lx="hlx", ly="hly", size="hsize", firstStrip="hfirst")).sort_values("hlx")
        qe = qe.sort_values("lx")
        m = pd.merge_asof(qe, he.drop(columns="pitchx"), left_on="lx", right_on="hlx", by=["detId","col"], direction="nearest")
        # same sensor, any column (diagnose "no hit in that column")
        anyh = he.groupby("detId").size()
        m["n_hits_sensor"] = m.detId.map(anyh).fillna(0).astype(int)
        out.append(m)
    rows.append(pd.concat(out))
M = pd.concat(rows, ignore_index=True)
M["type"] = stype(M.isPS.values, M.side.values)
M["has"] = M.hlx.notna()
M["dx_pitch"] = (M.lx - M.hlx) / M.pitchx           # strips
M["dx_um"] = (M.lx - M.hlx) * 1e4
M["dy_um"] = (M.ly - M.hly) * 1e4                    # along the strip / pixel column
M["same_cluster"] = M.has & (M.hfirst == M.minRow) & (M.hsize == M.width)
ra = {}
for t, g in M.groupby("type"):
    h = g[g.has]
    ra[t] = dict(n=len(g), frac_with_hit_same_col=float(g.has.mean()),
                 frac_ident_1um=float((h.dx_um.abs() < 1).sum() / len(g)),
                 frac_ident_1um_of_matched=float((h.dx_um.abs() < 1).mean()),
                 frac_dx_lt_half_strip_of_matched=float((h.dx_pitch.abs() < 0.5).mean()),
                 frac_same_firstStrip_and_width=float(g.same_cluster.mean()),
                 median_dx_um_all_matched=float(h.dx_um.median()),
                 median_dx_um_dx_lt_half_strip=float(h[h.dx_pitch.abs() < 0.5].dx_um.median()),
                 median_dx_pitch=float(h.dx_pitch.median()),
                 sigma68_dx_pitch=float((h.dx_pitch.quantile(.8413) - h.dx_pitch.quantile(.1587)) / 2),
                 median_dy_um=float(h.dy_um.median()), frac_dy_lt_1um=float((h.dy_um.abs() < 1).mean()))
    # barrel/endcap split of the shift
    for b, nm in ((1, "barrel"), (0, "endcap")):
        hb = h[h.isBarrel == b]
        ra[t][f"median_dx_um_{nm}"] = float(hb.dx_um.median()) if len(hb) else None
        ra[t][f"frac_ident_1um_of_matched_{nm}"] = float((hb.dx_um.abs() < 1).mean()) if len(hb) else None
R["3a_stub_vs_hit"] = ra

# barrel shift detail: per type and layer; sign relative to local x flips with module orientation, so also report |dx|
Mh = M[M.has & (M.dx_pitch.abs() < 0.5) & (M.isBarrel == 1)].copy()
Mh["layer"] = S.layer.values[Mh.sid.values]
Mh["adx"] = Mh.dx_um.abs()
R["3a_barrel_shift_um"] = {f"{t}|L{int(l)}": dict(n=int(len(g)), median_dx=float(g.dx_um.median()), median_abs_dx=float(g.adx.median()),
                           p16_abs=float(g.adx.quantile(.16)), p84_abs=float(g.adx.quantile(.84)), frac_pos_dx=float((g.dx_um > 0).mean()))
                           for (t, l), g in Mh.groupby(["type", "layer"])}
Me = M[M.has & (M.isBarrel == 0)]
R["3a_endcap_dx_um"] = {t: dict(n=int(len(g)), median=float(g.dx_um.median()), frac_abs_lt_1um=float((g.dx_um.abs() < 1).mean()), p99_abs=float(g.dx_um.abs().quantile(.99))) for t, g in Me.groupby("type")}
# unmatched diagnosis
nom = M[~M.has]
unm = M[M.has & (M.dx_pitch.abs() >= 0.5)]
R["3a_unmatched"] = dict(
    n_clusters=len(M), n_no_hit_same_sensor_col=int(len(nom)),
    of_which_no_hit_on_sensor_at_all=int((nom.n_hits_sensor == 0).sum()),
    of_which_hits_only_in_other_column=int((nom.n_hits_sensor > 0).sum()),
    n_nearest_hit_farther_than_half_strip=int(len(unm)),
    nearest_far_mean_stub_width=float(unm.width.mean()) if len(unm) else None,
    nearest_far_mean_hit_size=float(unm.hsize.mean()) if len(unm) else None,
    stub_width_dist_all={int(k): int(v) for k, v in M.width.value_counts().sort_index().items()},
    stub_width_dist_nearfar={int(k): int(v) for k, v in unm.width.value_counts().sort_index().items()},
    matched_hit_size_gt_stub_width=int((M.has & (M.hsize > M.width) & (M.dx_pitch.abs() < 0.5)).sum()),
    matched_hit_size_lt_stub_width=int((M.has & (M.hsize < M.width) & (M.dx_pitch.abs() < 0.5)).sum()))
fig, ax = plt.subplots(2, 2, figsize=(10, 7))
for a, (t, g) in zip(ax.flat, M[M.has].groupby("type")):
    a.hist(g.dx_pitch.clip(-2, 2), bins=161, range=(-2, 2)); a.set_yscale("log"); a.set_title(t)
    a.set_xlabel("(stub local x - offline hit local x) / pitch_x [strips]")
plt.tight_layout(); plt.savefig("a_dx_stub_vs_hit.png", dpi=110); plt.close()

# ---------------- 3b stub efficiency
TP0 = TP[(TP.bx == 0) & (TP.pt > 2)][["evt", "idx", "pt", "eta"]].rename(columns=dict(idx="tpIdx"))
Hm = H[H.tpIdx >= 0].copy(); Hm["mod"] = Hm.detId & ~3
Hm = Hm.merge(TP0, on=["evt", "tpIdx"])
lo = Hm[Hm.isLower == 1].groupby(["evt", "tpIdx", "mod"]).first().reset_index()[["evt", "tpIdx", "mod", "isBarrel", "layer", "isPS", "pt", "eta"]]
up = Hm[Hm.isLower == 0].groupby(["evt", "tpIdx", "mod"]).size().reset_index()[["evt", "tpIdx", "mod"]]
P = lo.merge(up, on=["evt", "tpIdx", "mod"])                # TP-matched module pairs, both sensors hit by same TP
Sg = S[S.genuine == 1].copy(); Sg["mod"] = Sg.in_detId & ~3
Sg = Sg[["evt", "tpIdx", "mod"]].drop_duplicates(); Sg["has_stub"] = 1
Sa = S.copy(); Sa["mod"] = Sa.in_detId & ~3; Sa = Sa[["evt", "mod"]].drop_duplicates(); Sa["any_stub"] = 1
P = P.merge(Sg, on=["evt", "tpIdx", "mod"], how="left").merge(Sa, on=["evt", "mod"], how="left").fillna(dict(has_stub=0, any_stub=0))
bins = [2, 3, 5, 10, 30, 65, 100, 1e9]; lab = ["2-3", "3-5", "5-10", "10-30", "30-65", "65-100", ">=100"]
P["pbin"] = pd.cut(P.pt, bins, labels=lab, right=False)
P["lname"] = np.where(P.isBarrel == 1, "B", "E") + P.layer.astype(int).astype(str)
eff = {}
eff["all"] = dict(n=len(P), eff=float(P.has_stub.mean()))
eff["by_pt"] = {k: dict(n=int(len(g)), eff=float(g.has_stub.mean())) for k, g in P.groupby("pbin", observed=True)}
eff["by_layer"] = {k: dict(n=int(len(g)), eff=float(g.has_stub.mean())) for k, g in P.groupby("lname")}
eff["by_pt_layer"] = {f"{l}|{k}": dict(n=int(len(g)), eff=float(g.has_stub.mean())) for (l, k), g in P.groupby(["lname", "pbin"], observed=True)}
eff["by_pt_barrel_eta<0.9"] = {k: dict(n=int(len(g)), eff=float(g.has_stub.mean())) for k, g in P[(P.isBarrel == 1) & (P.eta.abs() < 0.9)].groupby("pbin", observed=True)}
eff["by_pt_barrel_PS"] = {k: dict(n=int(len(g)), eff=float(g.has_stub.mean())) for k, g in P[(P.isBarrel == 1) & (P.isPS == 1)].groupby("pbin", observed=True)}
eff["by_pt_barrel_2S"] = {k: dict(n=int(len(g)), eff=float(g.has_stub.mean())) for k, g in P[(P.isBarrel == 1) & (P.isPS == 0)].groupby("pbin", observed=True)}
eff["note"] = "pairs: TP pt>2, bx==0, both sensors of a module have a rechit whose digi-sim-link majority TP is the same TP; success = genuine accepted TTStub on that module whose stub-association TP is the same TP"
R["3b_stub_eff"] = eff
fig, ax = plt.subplots(figsize=(8, 5))
for l, g in P.groupby("lname"):
    e = g.groupby("pbin", observed=True).has_stub.mean(); ax.plot(range(len(e)), e.values, "o-", label=l)
ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab); ax.set_xlabel("TP pT [GeV]"); ax.set_ylabel("fraction of TP-matched module pairs with genuine stub")
ax.legend(ncol=3, fontsize=7); ax.set_ylim(0, 1.02); plt.tight_layout(); plt.savefig("b_stub_eff.png", dpi=110); plt.close()

# ---------------- 3c L1 track resolution
q = TP.charge.values; r2inv = q * 0.0029979245800 * B_T / TP.pt.values / 2
t = 1.0 / np.tan(2 * np.arctan(np.exp(-TP.eta.values)))
TP["delphi"] = (TP.z0_helix.values - TP.vz.values) * 2 * r2inv / t
TP["phi_pca"] = np.arctan2(np.sin(TP.phi - TP.delphi), np.cos(TP.phi - TP.delphi))
TPs = TP[(TP.bx == 0) & (TP.pt > 2) & (TP.eta.abs() < 2.4) & (TP.z0_helix.abs() < 15)]
TPs = TPs[["evt", "idx", "pt", "eta", "phi", "phi_pca", "z0_helix", "d0_helix", "d0_prod", "event"]].rename(columns=dict(idx="tpIdx", pt="tp_pt", eta="tp_eta", phi="tp_phi"))
X = T[T.tpIdx >= 0].merge(TPs, on=["evt", "tpIdx"])
dphi = lambda a, b: np.arctan2(np.sin(a - b), np.cos(a - b))
X["d_z0_mm"] = (X.z0 - X.z0_helix) * 10
X["d_phi_pca_mrad"] = dphi(X.phi, X.phi_pca) * 1e3
X["d_phi_vtx_mrad"] = dphi(X.phi, X.tp_phi) * 1e3
X["d_eta"] = X.eta - X.tp_eta
X["d_pt_pct"] = (X.pt / X.tp_pt - 1) * 100
# d0 sign convention check: which sign of TP d0 matches TTTrack.d0()
e = X[X.coll == 1]
sg = {s: float(((e.d0 - s * e.d0_helix) * 1e4).std()) for s in (1, -1)}
sgn = 1 if sg[1] <= sg[-1] else -1
R["3c_d0_sign_check"] = dict(std_um_if_reco_minus_true=sg[1], std_um_if_reco_plus_true=sg[-1], used_sign=sgn)
X["d_d0_um"] = (X.d0 - sgn * X.d0_helix) * 1e4
s1 = lambda v: float((np.percentile(v, 84.13) - np.percentile(v, 15.87)) / 2) if len(v) >= 10 else None
pb = [2, 5, 10, 30, 65, 100, 1e9]; pl = ["2-5", "5-10", "10-30", "30-65", "65-100", ">=100"]
X["pbin"] = pd.cut(X.tp_pt, pb, labels=pl, right=False)
res = {}
for coll, cn in ((0, "prompt(l1tTTTracksFromTrackletEmulation)"), (1, "extended(l1tTTTracksFromExtendedTrackletEmulation)")):
    for eta_sel, en in ((X.eta.abs() < 2.4, "all"), (X.tp_eta.abs() < 0.9, "barrel|eta|<0.9")):
        g0 = X[(X.coll == coll) & eta_sel]
        for k in pl:
            g = g0[g0.pbin == k]
            d = dict(n=int(len(g)), z0_mm=s1(g.d_z0_mm), phi_pca_mrad=s1(g.d_phi_pca_mrad), phi_vertex_mrad=s1(g.d_phi_vtx_mrad),
                     eta=s1(g.d_eta), pt_pct=s1(g.d_pt_pct), d0_um=(s1(g.d_d0_um) if coll == 1 else None))
            res[f"{cn}|{en}|TP pT {k}"] = d
R["3c_resolution_1sigma"] = res
R["3c_info"] = dict(
    truth="TP from mix:MergedTrackTruth, bx==0 (signal+in-time PU), pt>2, |eta|<2.4, |z0_helix|<15 cm; z0 truth = z0 of TP helix propagated to PCA to beam line (0,0) (L1TrackNtupleMaker formula, B from IdealMagneticField); d0 truth likewise q*rp-1/(2 r2inv); phi truth phi_pca = TP phi at production vertex minus helix delphi (derived with B=3.8112 T); also phi at vertex; eta truth = TP eta; pT truth = TP pt",
    reco="TTTrack::z0(), phi(), eta(), momentum().perp(), d0() (prompt tracklet is a 4-parameter fit, d0() is 0, not reported)",
    matching="TTTrackAssociationMap::findTrackingParticlePtr non-null (genuine or loosely genuine), TTTrackAssociatorFromPixelDigis / ...Extended; every matched track counted (a TP can be matched by several tracks)",
    n_matched_tracks={int(c): int((X.coll == c).sum()) for c in (0, 1)}, n_tracks_total={int(c): int((T.coll == c).sum()) for c in (0, 1)})
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for a, (key, ttl) in zip(ax.flat, [("z0_mm", "z0 [mm]"), ("phi_pca_mrad", "phi [mrad]"), ("eta", "eta"), ("pt_pct", "pT_reco/pT_true-1 [%]"), ("d0_um", "d0 [um] (extended)")]):
    for cn in ("prompt", "extended"):
        for en, ls in (("all", "-"), ("barrel|eta|<0.9", "--")):
            k = [kk for kk in res if kk.startswith(cn) and f"|{en}|" in kk]
            y = [res[kk][key] if res[kk][key] is not None else np.nan for kk in k]
            if np.all(np.isnan(y)): continue
            a.plot(range(len(k)), y, "o" + ls, label=f"{cn} {en}")
    a.set_xticks(range(len(pl))); a.set_xticklabels(pl); a.set_yscale("log"); a.set_title("1 sigma " + ttl); a.set_xlabel("TP pT [GeV]")
ax.flat[0].legend(fontsize=6); plt.tight_layout(); plt.savefig("c_resolution.png", dpi=110); plt.close()
json.dump(R, open("results.json", "w"), indent=1, default=float)
print(json.dumps(R["3a_stub_vs_hit"], indent=1)[:3000]); print(json.dumps(R["3a_barrel_shift_um"],indent=1)); print(R["3a_endcap_dx_um"]); print(R["3a_unmatched"]); print(json.dumps(R["3b_stub_eff"]["by_pt"], indent=1)); print(R["3c_d0_sign_check"])
for k, v in res.items(): print(k, v)
