"""reco-tails step 3: tails of the best model (16x16 net on the cls+fpga fit) against the Cramer-Rao limit, causes, meaning, figure.
Inputs: reco-nn/test_errors.npz, reco-hitmodel/fits_hm/crlb_cls+fpga_test_disp.npz (per-track limit sigma, column 1 = with scattering),
reco-hitmodel/crlb_summary.json, tails_{test_disp,test_prompt}.npz (tails.py), tails2_{...}.npz (tails2.py).  Needs numpy + matplotlib (cluster venv).
Writes results.json, tails_cause.png.  Tail definition A: |error| > 4 x the track's own limit sigma (|eta| < 2.4); B: |error| > 4 x the limit sigma of its pT group (as best_dist.png)."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RECO = HERE.parent
TX = ["d0", "z0", "phi", "pt", "eta"]
UNIT = dict(d0="um", z0="um", phi="mrad", pt="%", eta="1e-4")
GR = [("pT 0-30", 0, 30), ("pT 30-65", 30, 65), ("pT 65-100", 65, 100), ("pT 100-135", 100, 135), ("pT 135-inf", 135, 1e9)]
GAUSS4 = 0.006334  # percent beyond 4 sigma
BE = np.load(RECO / "reco-nn" / "test_errors.npz")
CR = np.load(RECO / "reco-hitmodel" / "fits_hm" / "crlb_cls+fpga_test_disp.npz")["out"][:, 1]
SUM = json.load(open(RECO / "reco-hitmodel" / "crlb_summary.json"))["cls+fpga"]["ms"]
SP = {"disp": np.load(HERE / "tails_test_disp.npz"), "prompt": np.load(HERE / "tails_test_prompt.npz")}
S2 = {"disp": np.load(HERE / "tails2_test_disp.npz"), "prompt": np.load(HERE / "tails2_test_prompt.npz")}
pt, eta = SP["disp"]["pt"], np.abs(SP["disp"]["eta"])
assert np.array_equal(pt, BE["truth_test_disp|pt"])
OK = eta < 2.4  # the limit sigma collapses above (z0 median 12 um above 2.45 vs 4 mm below)
smp = lambda x: "prompt" if x == "z0" else "disp"
pc = lambda a, m: float(100 * np.mean(a[m])) if m.sum() else float("nan")
mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
R = {}
best = {x: BE[f"16x16|fit|{x}|fixed"] for x in TX}
pull = {x: best[x] / CR[:, i] for i, x in enumerate(TX)}
tailA = {x: np.abs(pull[x]) > 4 for x in TX}
gsig = lambda x: np.array([SUM[x][g] for g, _, _ in GR])


def grp(lo, hi):
    return OK & (pt >= lo) & (pt < hi)


def tailB(x):
    s = np.zeros(len(pt))
    for g, lo, hi in GR:
        s[(pt >= lo) & (pt < hi)] = SUM[x][g]
    return np.abs(best[x]) > 4 * s


R["meta"] = dict(rows=len(pt), distinct_truth_pt=int(len(np.unique(pt))), eta_lt_2p4=int(OK.sum()), gauss_beyond_4sigma_pct=GAUSS4,
                 note="z0 on prompt copies, others on displaced copies; limit sigma per track = crlb_cls+fpga column ms (test_disp rows, also used for z0)")
# 1. tail rates
R["tail_rates_pct"] = {x: {g: dict(A_per_track=pc(tailA[x], grp(lo, hi)), B_group_sigma_all_eta=pc(tailB(x), (pt >= lo) & (pt < hi)), n=int(grp(lo, hi).sum()),
                                  s68_pull=float((np.percentile(pull[x][grp(lo, hi)], 84.13) - np.percentile(pull[x][grp(lo, hi)], 15.87)) / 2))
                           for g, lo, hi in GR} for x in TX}
# 2a. scattering kinks (physical: prompt copy; displaced copy as check)
def kinks(t):
    k = t["kink"]
    dphi, exp, th = k[:, 0], k[:, 1], k[:, 4]
    cl = k[:, 2] / k[:, 0]
    al = -np.nansum(dphi * exp, 1) / np.nansum(exp ** 2, 1)
    return dict(bend=cl * (dphi + al[:, None] * exp) / th, bend_raw=cl * (dphi + exp) / th, dip=k[:, 3] / th, alpha=al)
KK = {s: kinks(SP[s]) for s in SP}
frac = lambda v, c: float(100 * np.mean(np.abs(v) > c))
def kstats(v):
    v = v[np.isfinite(v)]
    return dict(n=int(len(v)), rms=float(v.std()), mad_sigma=mad(v), gt3_pct=frac(v, 3), gt5_pct=frac(v, 5), gt10_pct=frac(v, 10))
R["kinks"] = {"gaussian": dict(gt3_pct=0.2700, gt5_pct=5.7e-5, gt10_pct=1.5e-21)}
for s in ("prompt", "disp"):
    R["kinks"][s] = {}
    for nm in ("dip", "bend", "bend_raw"):
        v = KK[s][nm]
        R["kinks"][s][nm] = {"all": kstats(v), "pT<30": kstats(v[pt < 30]), "pT>=135": kstats(v[pt >= 135])}
def kmax(s):
    b, z = np.abs(KK[s]["bend"]), np.abs(KK[s]["dip"])
    f = lambda a: np.nanmax(np.where(np.isfinite(a), a, -1), 1)
    return np.fmax(f(b), f(z))
KM = {s: kmax(s) for s in SP}
BINS = [0, 1, 2, 3, 5, 7, 1e9]
bl = lambda a, b: f"{a:g}-{'inf' if b > 1e8 else format(b, 'g')}"
R["kmax_vs_tail"] = {}
for x in TX:
    km = KM[smp(x)]
    for nm, lo, hi in (("pT<30", 0, 30), ("all pT", 0, 1e9)):
        m = grp(lo, hi)
        R["kmax_vs_tail"][f"{x} {nm}"] = {bl(a, b): dict(n=int((m & (km >= a) & (km < b)).sum()), tail_pct=pc(tailA[x], m & (km >= a) & (km < b))) for a, b in zip(BINS[:-1], BINS[1:])}
        R["kmax_vs_tail"][f"{x} {nm}"]["share_of_tails_kmax_gt5_pct"] = pc(km > 5, m & tailA[x])
        R["kmax_vs_tail"][f"{x} {nm}"]["share_of_core_kmax_gt5_pct"] = pc(km > 5, m & ~tailA[x])
# 2b. hits
def hflags(t):
    s = t["slot"]
    have, pu, dr = s[:, :, 0] == 1, np.abs(s[:, :, 5]), s[:, :, 7] == 1
    c = lambda a: np.nansum(a, 1) > 0
    return {"ambiguous slot (>1 candidate)": c(have & (s[:, :, 2] > 1)), "wrong cluster (chosen != nearest to sim hit)": c(have & (s[:, :, 3] == 1)),
            "merged cluster chosen": c(have & (s[:, :, 4] == 1)), "missing hit (sim hit, no reco hit)": c(s[:, :, 1] == 2),
            "kept hit with |pitch residual| > 4 sigma": c(have & (pu > 4) & ~dr), "good hit dropped (|residual| < 2 sigma)": c(dr & (pu < 2)),
            "bad hit dropped (|residual| > 4 sigma)": c(dr & (pu > 4)), "any hit dropped": c(dr)}
R["hit_flags"] = {}
for x in TX:
    F = hflags(SP[smp(x)])
    F["kink > 5 theta0 (any interior hit)"] = KM[smp(x)] > 5
    F["any of: kink>5, wrong cluster, kept bad hit, good hit dropped"] = F["kink > 5 theta0 (any interior hit)"] | F["wrong cluster (chosen != nearest to sim hit)"] | F["kept hit with |pitch residual| > 4 sigma"] | F["good hit dropped (|residual| < 2 sigma)"]
    for nm, lo, hi in (("pT<30", 0, 30), ("pT>=135", 135, 1e9)):
        m = grp(lo, hi)
        R["hit_flags"][f"{x} {nm}"] = dict(n_tail=int((m & tailA[x]).sum()), n_core=int((m & ~tailA[x]).sum()),
            flags={k: dict(tail_pct=pc(v, m & tailA[x]), core_pct=pc(v, m & ~tailA[x]), tail_rate_if_flag_pct=pc(tailA[x], m & v)) for k, v in F.items()})
# counterfactuals
R["counterfactual_rate_pct"] = {}
for x in TX:
    i, s = TX.index(x), smp(x)
    sg, sw = np.abs(S2[s]["sim_g"][:, :, i] / CR[:, i, None]) > 4, np.abs(S2[s]["simw_g"][:, :, i] / CR[:, i, None]) > 4
    arrs = {"actual fit R2 (no LUT, no net)": np.abs(SP[s]["err_fit"][:, i] / CR[:, i]) > 4, "actual fit W (no hit dropped)": np.abs(S2[s]["w_act"][:, i] / CR[:, i]) > 4,
            "actual fit R2 with oracle cluster": np.abs(SP[s]["err_orc"][:, i] / CR[:, i]) > 4, "sim hits + Gaussian hit noise, R2 (mean of 8 draws)": sg.mean(1),
            "sim hits + Gaussian hit noise, W (mean of 8 draws)": sw.mean(1), "sim hits, plain W fit, no noise": np.abs(SP[s]["err_sim"][:, i] / CR[:, i]) > 4, "best model (LUT + net)": tailA[x]}
    # the LUT of the best model is a per-track shift (fit_lut - fit_nolut); apply the same shift to the simulated errors
    nl, lu = BE[f"fit_nolut|{x}"], BE[f"fit_lut|{x}"]
    shift = 100 * ((1 + nl / 100) / (1 + lu / 100) - 1) if x == "pt" else nl - lu
    fix = lambda e: 100 * ((1 + e / 100) / (1 + shift[:, None] / 100) - 1) if x == "pt" else e - shift[:, None]
    sgl = np.abs(fix(S2[s]["sim_g"][:, :, i]) / CR[:, i, None]) > 4
    arrs["sim hits + Gaussian hit noise, R2, + LUT shift of the best model (mean of 8 draws)"] = sgl.mean(1)
    R["counterfactual_rate_pct"][x] = {nm: {g: pc(a.astype(float), grp(lo, hi)) for g, lo, hi in GR} for nm, a in arrs.items()}
    act, g0 = arrs["actual fit R2 (no LUT, no net)"], sg.mean(1)
    m = grp(0, 30)
    R["counterfactual_rate_pct"][x]["pT<30 P(tail in Gaussian-readout draws): actual-fit tails vs other tracks"] = (pc(g0, m & act), pc(g0, m & ~act))
# 2d. processing
R["processing_pT<30"] = {}
for i, x in enumerate(TX):
    t = {k: np.abs(BE[f"{k}|{x}"] / CR[:, i]) > 4 for k in ("fit_nolut", "fit_lut")}
    t["best"] = tailA[x]
    m = grp(0, 30)
    R["processing_pT<30"][x] = dict(rate_pct={k: pc(v, m) for k, v in t.items()}, n_tail={k: int((v & m).sum()) for k, v in t.items()},
        best_and_nolut=int((t["best"] & t["fit_nolut"] & m).sum()), best_only=int((t["best"] & ~t["fit_nolut"] & m).sum()), nolut_only=int((~t["best"] & t["fit_nolut"] & m).sum()),
        s68_pull={k: float((np.percentile(BE[f"{k}|{x}"][m] / CR[m, i], 84.13) - np.percentile(BE[f"{k}|{x}"][m] / CR[m, i], 15.87)) / 2) for k in ("fit_nolut", "fit_lut")} | {"best": R["tail_rates_pct"][x]["pT 0-30"]["s68_pull"]})
# 2e. prompt vs displaced
R["prompt_vs_disp_raw_fit_pT<30"] = {}
for i, x in enumerate(TX):
    a, b = [np.abs(SP[s]["err_fit"][:, i] / CR[:, i]) > 4 for s in ("disp", "prompt")]
    m = grp(0, 30)
    R["prompt_vs_disp_raw_fit_pT<30"][x] = dict(disp_pct=pc(a, m), prompt_pct=pc(b, m), both=int((a & b & m).sum()), disp_only=int((a & ~b & m).sum()), prompt_only=int((~a & b & m).sum()),
                                                  max_abs_diff_err=float(np.abs(SP["disp"]["err_fit"][:, i] - SP["prompt"]["err_fit"][:, i]).max()))
R["prompt_vs_disp_kinks_pT<30"] = {nm: {s: R["kinks"][s][nm]["pT<30"] for s in ("prompt", "disp")} for nm in ("dip", "bend")}
# 3. meaning
R["size_pT<30"] = {}
for i, x in enumerate(TX):
    m = grp(0, 30)
    e = np.abs(best[x])
    cv = {"d0": 1e-3, "z0": 1e-3, "phi": 1.0, "pt": 1.0, "eta": 1.0}[x]  # d0, z0 um -> mm for the mm column
    ent = dict(median_abs_err_tail=float(np.median(e[m & tailA[x]])), median_abs_err_core=float(np.median(e[m & ~tailA[x]])), median_sigma_limit=float(np.median(CR[m, i])),
               median_abs_pull_tail=float(np.median(np.abs(pull[x][m & tailA[x]]))), p90_abs_err_tail=float(np.percentile(e[m & tailA[x]], 90)), unit=UNIT[x], n_tail=int((m & tailA[x]).sum()))
    if x in ("d0", "z0"):
        ent["median_abs_err_tail_mm"], ent["median_abs_err_core_mm"] = ent["median_abs_err_tail"] / 1e3, ent["median_abs_err_core"] / 1e3
    if x == "pt":
        ent["median_abs_dpT_GeV_tail"] = float(np.median((e / 100 * pt)[m & tailA[x]]))
        ent["median_abs_dpT_GeV_core"] = float(np.median((e / 100 * pt)[m & ~tailA[x]]))
        ent["median_pT_GeV_tail"], ent["median_pT_GeV_core"] = float(np.median(pt[m & tailA[x]])), float(np.median(pt[m & ~tailA[x]]))
    R["size_pT<30"][x] = ent
R["size_groupB_pT<30"] = {}
for i, x in enumerate(TX):
    m = (pt < 30)
    tb = tailB(x)
    e = np.abs(best[x])
    R["size_groupB_pT<30"][x] = dict(n_tail=int((m & tb).sum()), median_abs_err_tail=float(np.median(e[m & tb])), median_abs_err_core=float(np.median(e[m & ~tb])), unit=UNIT[x],
                                     tail_share_in_endcap_eta_ge_0p9_pct=pc(eta >= 0.9, m & tb), core_share_in_endcap_pct=pc(eta >= 0.9, m & ~tb))
R["chi2_flags_pT<30"] = {}
CUTS = (1.5, 2, 3, 5)
m = grp(0, 30)
anyt = np.zeros(len(pt), bool)
for x in TX:
    anyt |= tailA[x]
for x in TX + ["any parameter"]:
    t_ = SP[smp(x)] if x != "any parameter" else SP["disp"]
    tl = anyt if x == "any parameter" else tailA[x]
    ch = t_["info"][:, 0] / t_["info"][:, 1]
    ch0 = t_["info"][:, 2] / np.maximum(2 * t_["info"][:, 4] - 5, 1)
    R["chi2_flags_pT<30"][x] = dict(n_tail=int((m & tl).sum()), median_chi2_ndf_tail=float(np.median(ch[m & tl])), median_chi2_ndf_core=float(np.median(ch[m & ~tl])),
        final_chi2_after_drop={str(c): dict(caught_pct=pc(ch > c, m & tl), flagged_all_pct=pc(ch > c, m)) for c in CUTS},
        chi2_before_drop={str(c): dict(caught_pct=pc(ch0 > c, m & tl), flagged_all_pct=pc(ch0 > c, m)) for c in CUTS})
# energy-loss proxy
R["curvature_scale_alpha_minus_1"] = {}
for g, lo, hi in GR:
    mm = (pt >= lo) & (pt < hi)
    a = KK["prompt"]["alpha"][mm]
    R["curvature_scale_alpha_minus_1"][g] = dict(median=float(np.nanmedian(a) - 1), mad_sigma=mad(a[np.isfinite(a)]), n=int(mm.sum()))
R["alpha_tail_vs_core_pT<30"] = {x: dict(median_abs_alpha_m1_tail=float(np.nanmedian(np.abs(KK[smp(x)]["alpha"][m & tailA[x]] - 1))), core=float(np.nanmedian(np.abs(KK[smp(x)]["alpha"][m & ~tailA[x]] - 1)))) for x in TX}
json.dump(R, open(HERE / "results.json", "w"), indent=1, default=float)

# figure: kink distribution vs Gaussian (left), tail rate vs pT: actual vs real scattering + Gaussian hits (right)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import erf, sqrt, pi
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
a = ax[0]
v = np.r_[KK["prompt"]["dip"][np.isfinite(KK["prompt"]["dip"])], KK["prompt"]["bend"][np.isfinite(KK["prompt"]["bend"])]]
bins = np.linspace(-12, 12, 97)
h, e = np.histogram(v, bins=bins, density=True)
c = (e[1:] + e[:-1]) / 2
a.semilogy(c[h > 0], h[h > 0], "o", color="#1f5fa8", ms=5, label=f"measured kinks, {len(v):,}")
xx = np.linspace(-12, 12, 400)
a.semilogy(xx, np.exp(-xx ** 2 / 2) / sqrt(2 * pi), "-", color="#c0392b", lw=2, label="Gaussian, $\\sigma=\\theta_0$ (Highland)")
a.set_ylim(1e-6, 10)
a.set_xlabel("scattering angle at a layer / $\\theta_0$ (both planes)")
a.set_ylabel("probability density")
gt = lambda k: 100 * np.mean(np.abs(v) > k)
a.text(0.98, 0.99, f"beyond 3 $\\theta_0$: {gt(3):.1f} % (Gaussian 0.27 %)\nbeyond 5 $\\theta_0$: {gt(5):.2f} % (Gaussian 6e-5 %)", transform=a.transAxes, ha="right", va="top", fontsize=12.5)
a.legend(loc="lower center", fontsize=12, frameon=False)
a.set_title("Truth scattering is not Gaussian", fontsize=15)
b = ax[1]
xs = np.arange(len(GR))
cols = dict(d0="#1f5fa8", phi="#2e8b57", eta="#c07a1a")
for x in ("d0", "phi", "eta"):
    act = [R["counterfactual_rate_pct"][x]["best model (LUT + net)"][g] for g, _, _ in GR]
    cf = [R["counterfactual_rate_pct"][x]["sim hits + Gaussian hit noise, R2, + LUT shift of the best model (mean of 8 draws)"][g] for g, _, _ in GR]
    lab = dict(d0="$d_0$", phi="$\\phi$", eta="$\\eta$")[x]
    b.semilogy(xs, act, "o-", color=cols[x], lw=2.2, ms=8)
    b.semilogy(xs, cf, "s--", color=cols[x], lw=2.2, ms=7, mfc="white")
    b.text(4.08, act[-1] * dict(d0=0.8, phi=1.25, eta=1.0)[x], lab, color=cols[x], va="center", fontsize=14)
b.axhline(GAUSS4, color="#c0392b", lw=2)
b.text(-0.1, GAUSS4 * 1.3, "Gaussian: 0.006 %", color="#c0392b", ha="left", fontsize=13)
b.set_xticks(xs)
b.set_xticklabels(["0-30", "30-65", "65-100", "100-135", ">135"])
b.set_xlabel("$p_T$ [GeV]")
b.set_ylabel("tracks with |error| > 4 x own limit $\\sigma$ [%]")
b.set_ylim(3e-3, 8)
from matplotlib.lines import Line2D
b.legend([Line2D([], [], color="k", marker="o", lw=2.2), Line2D([], [], color="k", ls="--", marker="s", mfc="white", lw=2.2)], ["best model, real hits", "true scattering + Gaussian hit noise"], fontsize=12, frameon=False, loc="upper left")
b.set_xlim(-0.2, 4.4)
b.set_title("Low $p_T$: scattering alone gives the tail", fontsize=15)
fig.tight_layout()
fig.savefig(HERE / "tails_cause.png", dpi=170)
print("done")
