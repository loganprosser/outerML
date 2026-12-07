"""bias study, hypotheses (a)-(e): numbers -> hyp.json, figure plots/hyp.pdf.  Run: bash run.sh hyp.py   (needs fit_all.py, fixed_fit.py output; 1 process)
Units: d0 um, z0 mm, phi mrad, pT % of pT (100 (pT_fit / pT_true - 1)), eta 1e-4; 1 sigma = (P84.13 - P15.87) / 2 of (estimate - truth).  Medians = median of the error."""
import json
from pathlib import Path

import numpy as np

import evaluate as EV
import explain as X
import field as FL
import gf as G
import torch

HERE = Path(__file__).resolve().parent
M = HERE.parent
O = M.parents[1]
K = G.K_FF
s68 = EV.s68
OUT = {}
P5 = ("d0", "z0", "phi", "pt", "eta")
EB = [(0, .3), (.3, .6), (.6, .9), (.9, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4)]
med = lambda x: float(np.median(x))
ld = lambda n: np.load(M / "data" / f"{n}.npz")
sd = lambda n: np.load(HERE / "data" / f"{n}_sim.npz")
fd = lambda n, k: np.load(HERE / "data" / f"fit_{n}_{k}.npz")
fx = lambda n, k: np.load(HERE / "data" / f"fix_{n}_{k}.npz")
T = np.load(HERE / "data" / "truth_extra.npz")
R = np.load(O / "hls4ml" / "reco" / "reco-hits" / "reco_hits.npz")
NH = (R["reco"][:, :, 0] != -999).sum(1) >= 3


def prof(e, eta, ok, col, fn=med):
    return [fn(e[ok & (eta >= lo) & (eta < hi), col]) for lo, hi in EB]


# ---------------------------------------------------------------- (a) field
a = OUT["a_field"] = {}
for name in ("test_disp", "test_prompt"):
    d = ld(name)
    eta = d["eta"]
    r, s = fd(name, "reco"), fd(name, "sim")
    ok = r["ok"] & s["ok"]
    a[name] = dict(n=int(ok.sum()), abseta_bins=EB,
                   pt_median_err_reco_plain=prof(r["e"], eta, ok, 3), pt_median_err_sim_plain=prof(s["e"], eta, ok, 3),
                   pt_median_err_reco_fix=prof(fx(name, "reco")["e_fix"], eta, ok, 3), pt_median_err_sim_fix=prof(fx(name, "sim")["e_fix"], eta, ok, 3),
                   s68_all=dict(reco_plain=[s68(r["e"][ok, j]) for j in range(5)], reco_fix=[s68(fx(name, "reco")["e_fix"][ok, j]) for j in range(5)],
                                sim_plain=[s68(s["e"][ok, j]) for j in range(5)], sim_fix=[s68(fx(name, "sim")["e_fix"][ok, j]) for j in range(5)]))
    c = d["c_t"]
    for tag, e in (("reco_plain", r["e"]), ("sim_plain", s["e"]), ("reco_fix", fx(name, "reco")["e_fix"]), ("sim_fix", fx(name, "sim")["e_fix"])):
        for rg, m in (("barrel_abseta_lt_0.6", eta < .6), ("forward_abseta_gt_1.6", eta > 1.6)):
            mm = ok & m & (np.abs(c) > 0.03) & (np.abs(c) < 0.3)
            # least-squares slope through the origin of the per-bin median error vs c (odd in c)
            cb = np.array([-.3, -.15, -.08, -.03, .03, .08, .15, .3])
            xs, yp, yd = [], [], []
            for lo, hi in zip(cb[:-1], cb[1:]):
                q = ok & m & (c >= lo) & (c < hi)
                if q.sum() >= 15 and not (lo < 0 < hi):
                    xs.append(med(c[q])); yp.append(med(e[q, 2])); yd.append(med(e[q, 0]))
            xs = np.array(xs)
            a[name][f"codd_slope_{tag}_{rg}"] = dict(phi_mrad_per_GeVinv=float((xs * np.array(yp)).sum() / (xs * xs).sum()), d0_um_per_GeVinv=float((xs * np.array(yd)).sum() / (xs * xs).sum()), n=int(mm.sum()))
# local curvature of consecutive hit triples (sim hits, train tracks with 6 hits, pT >= 15 GeV): B_eff = 3.811 T x kappa_triple / (K |c_true|)
n = 43658
S = sd("train_disp")
h, mk, ct, pt = S["h"][:n], S["mk"][:n], S["c_t"][:n], S["pt"][:n]


def circ(p1, p2, p3):
    ab, bc, ca = p2 - p1, p3 - p2, p1 - p3
    cr = ab[:, 0] * (p3 - p1)[:, 1] - ab[:, 1] * (p3 - p1)[:, 0]
    return 2 * cr / (np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1) * np.linalg.norm(ca, axis=1))


m6 = (mk.sum(1) == 6) & (pt >= 15)
H = h[m6]
rat, zm, rm = [], [], []
for i in range(4):
    rat.append(np.abs(circ(H[:, i, :2], H[:, i + 1, :2], H[:, i + 2, :2])) / (K * np.abs(ct[m6])))
    zm.append(np.abs(H[:, i:i + 3, 2]).mean(1)); rm.append(np.hypot(H[:, i:i + 3, 0], H[:, i:i + 3, 1]).mean(1))
rat, zm, rm = map(np.concatenate, (rat, zm, rm))
ze = [0, 20, 40, 60, 80, 100, 130, 160, 190, 220, 270]
a["triples_B_eff"] = dict(unit="B_eff = 3.811 T x median of triple curvature / (K_FF |c_true|); consecutive sim-hit triples of 6-hit train tracks, pT >= 15 GeV", n_triples=int(len(rat)),
                          z_bins_cm=ze, mean_abs_z_cm=[float(zm[(zm >= lo) & (zm < hi)].mean()) for lo, hi in zip(ze[:-1], ze[1:])],
                          B_eff_T=[3.811 * med(rat[(zm >= lo) & (zm < hi)]) for lo, hi in zip(ze[:-1], ze[1:])],
                          n=[int(((zm >= lo) & (zm < hi)).sum()) for lo, hi in zip(ze[:-1], ze[1:])],
                          B_eff_T_r_lt_60cm_vs_r_gt_75cm_at_z_80_100=[3.811 * med(rat[(zm >= 80) & (zm < 100) & (rm < 60)]), 3.811 * med(rat[(zm >= 80) & (zm < 100) & (rm > 75)])])
a["field_table"] = json.load(open(HERE / "field_table.json"))
a["simhit_momentum_branches"] = "none in the ntuple (sim_px/py/pz only at the production vertex; simhit_* has x y z eloss tof): the local field B = (dphi/ds) pT / (0.3 q) between consecutive simhits cannot be formed; the triple-curvature profile above replaces it"
# closed vs quad
tab = FL.tables(FL.load_table())
b = {k: torch.tensor(S[k][:3000], dtype=torch.float64) for k in ("h", "mk", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
p, sarc = FL.true_helix(b)
dq = FL.delta_quad(p, sarc, lambda z: FL.interp(z, tab[0], tab[1])); dc = FL.delta_closed(p, sarc, tab)
mm = b["mk"] > 0
a["closed_vs_quad_um"] = dict(median=float(1e4 * (dq - dc).norm(dim=-1)[mm].median()), P99=float(1e4 * (dq - dc).norm(dim=-1)[mm].quantile(.99)))
a["fix_variants_test_disp_reco_s68"] = {m: [s68(fx("test_disp", "reco")["e_" + m][:, j]) for j in range(5)] for m in ("plain", "fix", "last", "quad")}
a["fix_variants_test_disp_sim_s68"] = {m: [s68(fx("test_disp", "sim")["e_" + m][:, j]) for j in range(5)] for m in ("plain", "fix", "last", "quad")}

# ---------------------------------------------------------------- (b) energy loss
bq = OUT["b_eloss"] = {}
bq["simhit_eloss_all_MeV"] = dict(note="sum of simhit_eloss over all simhits of the track (sensors only: a lower bound of the energy lost in the tracker)", median=1e3 * med(T["eloss_all"][NH]),
                                  P16_P84=[1e3 * float(np.percentile(T["eloss_all"][NH], q)) for q in (16, 84)])
sims = []
for name, nmax in (("train_disp", 43658), ("hold_disp", None), ("test_disp", None)):
    d, s = ld(name), fd(name, "sim")
    k = nmax or len(d["pt"])
    sims.append((d["pt"][:k], d["eta"][:k], d["c_t"][:k], s["e"][:k], s["ok"][:k]))
pt_, eta_, c_, e_, ok_ = (np.concatenate([x[i] for x in sims]) for i in range(5))
bm = ok_ & (eta_ < 0.6)
ib = [(1.9, 3), (3, 5), (5, 8), (8, 14), (14, 25), (25, 50)]
bins = []
for lo, hi in ib:
    q = bm & (pt_ >= lo) & (pt_ < hi)
    bins.append(dict(pt=[lo, hi], n=int(q.sum()), inv_pt_mean=float((1 / pt_[q]).mean()), pt_median_err=med(e_[q, 3]), pt_median_err_se=float(1.2533 * e_[q, 3].std() / np.sqrt(q.sum())), phi_median_err_times_sign_c=med(e_[q, 2] * np.sign(c_[q])),
                     phi_per_c=med(e_[q, 2] * np.sign(c_[q])) / float(np.abs(c_[q]).mean())))
bq["barrel_abseta_lt_0.6_sim_plain_fit"] = dict(n=int(bm.sum()), bins=bins)
x = np.array([b_["inv_pt_mean"] for b_ in bins]); y = np.array([b_["pt_median_err"] for b_ in bins]); w = np.array([1 / b_["pt_median_err_se"] ** 2 for b_ in bins])
A = np.stack([np.ones_like(x), x], 1)
co = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y))
bq["pt_err_vs_inv_pt_fit"] = dict(model="median pT error [% of pT] = a + b / pT", a=float(co[0]), b_pct_GeV=float(co[1]), implied_energy_loss_MeV=float(-10 * co[1]),
                                  se_b=float(np.sqrt(np.linalg.inv(A.T @ (A * w[:, None]))[1, 1])))
cc = np.abs(c_[bm]); sg = np.sign(c_[bm]); ph = e_[bm, 2] * sg
A2 = np.stack([cc, cc ** 2], 1)
co2 = np.linalg.lstsq(A2, ph, rcond=None)[0]
q = bm & (pt_ < 14)
bq["phi_err_odd_in_c_barrel"] = dict(model="median over tracks of phi error x sign(c) = a |c| + b c^2 (least squares on tracks)", note="positive = the fit's phi is rotated with the sense of the bending", a_mrad_per_GeVinv=float(co2[0]), b_mrad_per_GeVinv2=float(co2[1]))
bq["expected_sign_of_energy_loss"] = "p falls along the track: the fit, which averages the curvature over r = 25-110 cm, over-estimates the curvature at the vertex, so its pT is LOWER than the true pT (negative pT error, growing as 1/pT); the observed pT error is positive and grows with |eta| and does not grow as 1/pT"
# d0/phi odd bias per true c after the field fix, in the barrel
for nm, f_ in (("barrel_sim_fix_test_disp", ("test_disp", "sim")),):
    d, e = ld(f_[0]), fx(*f_)["e_fix"]
    q = d["eta"] < 0.6
    xs = [med(d["c_t"][q & (d["c_t"] >= lo) & (d["c_t"] < hi)]) for lo, hi in [(.1, .2), (.2, .55)]]
    bq[nm] = dict(c_bins=[(.1, .2), (.2, .55)], mean_c=xs, phi_med=[med(e[q & (d["c_t"] >= lo) & (d["c_t"] < hi), 2]) for lo, hi in [(.1, .2), (.2, .55)]], phi_med_negc=[med(e[q & (d["c_t"] <= -lo) & (d["c_t"] > -hi), 2]) for lo, hi in [(.1, .2), (.2, .55)]])

# ---------------------------------------------------------------- (c) truth definition / data preparation
cq = OUT["c_truth"] = {}
ok = NH
dz = T["pca_dz"][ok] - T["vz"][ok]
cq["sim_pca_dz_minus_production_vertex_z_um"] = dict(median=1e4 * med(dz), std_robust=1e4 * s68(dz), note="a constant offset: the helix fit's z0 reproduces the production vertex z (median fit z0 - vz below)")
d = ld("test_prompt"); r, s = fd("test_prompt", "reco"), fd("test_prompt", "sim")
idx = sd("test_prompt")["idx"]
vz = T["vz"][NH][idx]
mir = d["mirror"]
zfit = np.where(mir, -1, 1) * (d["z0"] + s["e"][:, 1] / 10)
cq["sim_fit_z0_minus_vertex_z_um_test_prompt"] = dict(median=1e4 * med(zfit - vz), s68=1e4 * s68(zfit - vz))
cq["median_z0_error_mm"] = dict(sim_fit=med(s["e"][:, 1]), reco_fit=med(r["e"][s["ok"] & r["ok"], 1]), reco_fit_minus_sim_fit_median_of_difference=med((r["e"][:, 1] - s["e"][:, 1])[s["ok"] & r["ok"]]))
# d0 from the production vertex and momentum direction
d0v = -T["vx"] * np.sin(T["sim_phi"]) + T["vy"] * np.cos(T["sim_phi"])
cq["pca_dxy_vs_vertex_d0_um"] = dict(median_abs_diff=1e4 * med(np.abs(T["pca_dxy"] - d0v)[NH & np.isfinite(d0v)]), median_abs_pca_dxy=1e4 * med(np.abs(T["pca_dxy"][NH])), median_abs_vertex_d0=1e4 * med(np.abs(d0v[NH & np.isfinite(d0v)])),
                                     production_vertex_xy_median_um=1e4 * med(np.hypot(T["vx"], T["vy"])[NH & np.isfinite(T["vx"])]), bsp_xy_cm="9.2e-6, -2.4e-7 (beam spot at the origin)")
# mirror copies and displaced copies (train sim fits, plain)
tr, trs = ld("train_disp"), fd("train_disp", "sim")
n = 43658
e0_copy = trs["e"]  # copy 0 (not mirrored), sim hits, plain fit
cq["mirror_copies_note"] = "train_disp rows 0..43657 are all unmirrored (copy 0); a mirrored copy is rows 43658..87315 (copy 1)"
S2 = sd("train_disp")
sl1 = slice(n, 2 * n)
r1 = G.load(M / "data" / "train_disp.npz", torch.device("cpu"))[0]
b1 = G.sub(r1, sl1)
with torch.no_grad():
    p1, _, _, _ = G.plain(b1)
e1 = G.errors(p1, b1).numpy()
mir1 = tr["mirror"][sl1]
tr_mir = dict(copy1_mirror_fraction=float(mir1.mean()))
# the same tracks, the sim fit
b2 = {k: torch.tensor(S2[k][sl1], dtype=torch.float64) for k in ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
b2 = G.prep(b2)
with torch.no_grad():
    p2, _, _, _ = G.plain(b2)
e2 = G.errors(p2, b2).numpy()
eta1, c1 = tr["eta"][sl1], tr["c_t"][sl1]
fw = eta1 > 1.6
xs = lambda e, m: float(sum(med(c1[m & (c1 >= lo) & (c1 < hi)]) * med(e[m & (c1 >= lo) & (c1 < hi), 2]) for lo, hi in [(-.3, -.08), (.08, .3)]) / sum(med(c1[m & (c1 >= lo) & (c1 < hi)]) ** 2 for lo, hi in [(-.3, -.08), (.08, .3)]))
eta0, c0 = tr["eta"][:n], tr["c_t"][:n]
fw0 = eta0 > 1.6
xs0 = float(sum(med(c0[fw0 & (c0 >= lo) & (c0 < hi)]) * med(e0_copy[fw0 & (c0 >= lo) & (c0 < hi), 2]) for lo, hi in [(-.3, -.08), (.08, .3)]) / sum(med(c0[fw0 & (c0 >= lo) & (c0 < hi)]) ** 2 for lo, hi in [(-.3, -.08), (.08, .3)]))
cq["mirrored_copy_sim_fit_forward"] = dict(note="same training tracks: copy 0 (not mirrored, displaced) and copy 1 (mirrored in z, a different displacement)", n_tracks_each=n,
                                          pt_median_err_abseta_gt_1p6_mirrored=med(e2[fw, 3]), pt_median_err_abseta_gt_1p6_not_mirrored=med(e0_copy[fw0, 3]),
                                          phi_slope_mrad_per_GeVinv_mirrored=xs(e2, fw), phi_slope_mrad_per_GeVinv_not_mirrored=xs0)
cq["displaced_vs_prompt_sim_fit"] = {nm: dict(d0_s68_um=s68(fd(nm, "sim")["e"][:, 0]), phi_s68_mrad=s68(fd(nm, "sim")["e"][:, 2]), pt_median_err_fwd_pct=med(fd(nm, "sim")["e"][ld(nm)["eta"] > 1.6, 3]),
                                           codd_phi_slope_fwd=a[nm]["codd_slope_sim_plain_forward_abseta_gt_1.6"]) for nm in ("test_prompt", "test_disp")}
cq["codd_prompt_test_prompt_sim_plain"] = a["test_prompt"]["codd_slope_sim_plain_forward_abseta_gt_1.6"]

# ---------------------------------------------------------------- (d) hit level
dq_ = OUT["d_hits"] = {}
d, r, s = ld("test_prompt"), fd("test_prompt", "reco"), fd("test_prompt", "sim")
ok = r["ok"] & s["ok"]
dq_["reco_minus_sim_median_error_by_abseta"] = {t: [med((r["e"][:, j] - s["e"][:, j])[ok & (d["eta"] >= lo) & (d["eta"] < hi)]) for lo, hi in EB] for j, t in enumerate(P5)}
dq_["hit_bias_json"] = json.load(open(M / "hit_bias.json"))
# plain fit on reco hits with the class medians of (reco - sim) removed (along- and across-strip), from test_prompt itself as an upper bound on what a calibration could remove
Dm = ld("test_prompt")
bat = {k: torch.tensor(Dm[k], dtype=torch.float64) for k in ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
cls = np.where(Dm["mk"] > 0, X.classes({k: Dm[k] for k in ("U", "lam", "h")}), "")
hb = dq_["hit_bias_json"]
shift = np.zeros(Dm["h"].shape)
for cname, v in hb.items():
    mcl = cls == cname
    shift += mcl[..., None] * (1e-4 * v["median_across_um"] * Dm["U"][..., 1] + 1e-4 * v["median_along_um"] * Dm["U"][..., 2])
bat["h"] = bat["h"] - torch.tensor(shift)
bat = G.prep(bat)
with torch.no_grad():
    pc = []
    for i in range(0, len(bat["h"]), 8192):
        c = G.sub(bat, slice(i, i + 8192)); pc.append(G.errors(G.plain(c)[0], c))
ec = torch.cat(pc).numpy()
dq_["plain_fit_with_class_median_hit_offset_removed_test_prompt"] = dict(note="per hit class, subtract the median of (reco - sim) across and along the strips (hit_bias.json, measured on these same test_prompt hits: an upper bound)", n=int(ok.sum()),
                                                                          s68_plain=[s68(r["e"][ok, j]) for j in range(5)], s68_corrected=[s68(ec[ok, j]) for j in range(5)],
                                                                          median_plain=[med(r["e"][ok, j]) for j in range(5)], median_corrected=[med(ec[ok, j]) for j in range(5)], median_sim=[med(s["e"][ok, j]) for j in range(5)])

# ---------------------------------------------------------------- (e) eta / z0: outlier hits
eq = OUT["e_outliers"] = {}
idx = sd("test_prompt")["idx"]
reco, sim = R["reco"][NH][idx], R["sim"][NH][idx]
n_tr = len(reco)
pull = np.full(Dm["mk"].shape + (2,), np.nan)
dist = np.full(Dm["mk"].shape, np.nan)
paired = np.ones(n_tr, bool)
for i in range(n_tr):
    v = reco[i, :, 0] != -999
    o = np.argsort(np.linalg.norm(reco[i][v], axis=1))
    o2 = np.argsort(np.linalg.norm(sim[i][v], axis=1))
    nn = v.sum()
    assert np.allclose(reco[i][v][o], Dm["h"][i, :nn]), i
    if not np.array_equal(o, o2):
        paired[i] = False
    dd = reco[i][v][o] - sim[i][v][o]
    U, lam = Dm["U"][i, :nn], Dm["lam"][i, :nn]
    pull[i, :nn] = np.stack([np.einsum("nk,nk->n", dd, U[:, :, 1]) / np.sqrt(lam[:, 1]), np.einsum("nk,nk->n", dd, U[:, :, 2]) / np.sqrt(lam[:, 2])], 1)
    dist[i, :nn] = np.linalg.norm(dd, axis=1)
mkb = Dm["mk"] > 0
mxp = np.nanmax(np.abs(np.where(mkb[..., None], pull, 0)), axis=(1, 2))
CUTP = 3.0
out_trk = paired & (mxp > CUTP)
rm = r["removed"]
eq["definition"] = f"pull = (reco - sim hit position) along the across / along strip axis over the stated sigma (explain.measured axes); outlier hit: |pull| > {CUTP} on either axis; tracks whose reco/sim hit ordering by radius differs are left out ({int((~paired).sum())})"
eq["n_tracks"] = int(paired.sum())
eq["frac_tracks_with_outlier_hit"] = float(out_trk[paired].mean())
eq["frac_tracks_with_a_hit_beyond_5_sigma"] = float((paired & (mxp > 5)).mean())
eq["frac_tracks_with_a_hit_beyond_10_sigma"] = float((paired & (mxp > 10)).mean())
eq["frac_hits_outlier"] = float((np.abs(pull).max(-1) > CUTP)[mkb & paired[:, None]].mean())
eq["pull_P50_P99_P99.9_of_all_hits_across_along"] = [[float(np.nanpercentile(np.abs(pull[..., j])[mkb & paired[:, None]], q)) for q in (50, 99, 99.9)] for j in (0, 1)]
rmd = (rm >= 0) & paired
eq["chi2_rule_flags_tracks_frac"] = float((rm >= 0)[paired].mean())
hit_out = np.abs(pull).max(-1) > CUTP
ri = np.clip(rm, 0, 5)
removed_is_outlier = hit_out[np.arange(n_tr), ri] & rmd
eq["of_flagged_tracks_the_removed_hit_is_an_outlier_frac"] = float(removed_is_outlier[rmd].mean())
eq["of_outlier_tracks_chi2_rule_removes_an_outlier_hit_frac"] = float(removed_is_outlier[out_trk].mean())
eq["of_outlier_tracks_chi2_rule_flags_any_hit_frac"] = float(rmd[out_trk].mean())
eq["removed_hit_pull_P50_P90"] = [float(np.percentile(np.abs(pull[np.arange(n_tr), ri][rmd]).max(-1), q)) for q in (50, 90)]
eq["removed_hit_is_in_which_class"] = None
eq["s68_by_subset"] = {}
for nm, m in (("tracks_with_outlier_hit", out_trk), ("tracks_without_outlier_hit", paired & ~out_trk)):
    q = m & r["ok"]
    eq["s68_by_subset"][nm] = dict(n=int(q.sum()), plain=[s68(r["e"][q, j]) for j in range(5)], chi2_removal=[s68(r["e_rm"][q, j]) for j in range(5)], sim_hits=[s68(s["e"][q, j]) for j in range(5)])
# oracle: drop every hit whose pull exceeds the cut (uses the sim hits), refit
mk2 = Dm["mk"] * (~hit_out).astype(float)
keep = mk2.sum(1) >= 3
mk2 = np.where(keep[:, None], mk2, Dm["mk"])
bo = {k: torch.tensor(Dm[k], dtype=torch.float64) for k in ("h", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")}
bo["mk"] = torch.tensor(mk2, dtype=torch.float64)
bo = G.prep(bo)
with torch.no_grad():
    po = []
    for i in range(0, len(bo["h"]), 8192):
        c = G.sub(bo, slice(i, i + 8192)); po.append(G.errors(G.plain(c)[0], c))
eo = torch.cat(po).numpy()
np.save(HERE / "data" / "e_oracle_test_prompt.npy", eo)
eq["oracle_outlier_removal_all_tracks"] = dict(n=int(ok.sum()), plain=[s68(r["e"][ok, j]) for j in range(5)], chi2_removal=[s68(r["e_rm"][ok, j]) for j in range(5)], oracle=[s68(eo[ok, j]) for j in range(5)])
json.dump(OUT, open(HERE / "hyp.json", "w"), indent=1, default=float)
print("hyp.json written")
