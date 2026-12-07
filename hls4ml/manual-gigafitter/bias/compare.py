"""bias study, the comparison on the test tracks -> bias.json, plots/profiles.pdf, plots/codd.pdf, plots/hyp.pdf.   Run: bash run.sh compare.py   (after fit_all.py, fixed_fit.py, hyp.py)
Per parameter t (d0 um, z0 mm, phi mrad, pT % of pT, eta 1e-4; z0 on test_prompt, the others on test_disp: evaluate.SET), rows, all on the same tracks:
  plain fit | plain + 1 hit removed (lin.py chi2 rule) | plain + |eta_fit| LUT (20 quantile bins) | plain + (|eta_fit| x c_fit) LUT (10 x 8) | fixed fit (field, both steps) | fixed fit, step 2 only |
  fixed fit + energy-loss term | fixed fit + 1 hit removed | plain + NN3 (16x16, mean correction of the 5 seeds)
LUTs: median of the plain-fit error per cell on the first 43,658 train_disp rows (reco hits), applied to the test tracks by the fit's own |eta_fit|, c_fit; nothing is fitted on a test track.
Held-out half B = permutation(rng 11)[N/2:] of the 12,126 test tracks (the d0 split of learn_d0.py), the same half for all five parameters; 'all' = all 12,126 test tracks.
1 sigma = (P84.13 - P15.87) / 2.  W/T/L: 20 cells (4 |eta| regions x 5 true-pT groups, evaluate.REG / PT) on half B, evaluate.boot (paired, 400 resamples, 95 % interval) of s68(row) - s68(plain fit)."""
import glob
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

import evaluate as EV

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
M = HERE.parent
K = 0.003 * 3.811
PAR = EV.PAR
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
EB = [(0, .3), (.3, .6), (.6, .9), (.9, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4)]
s68 = EV.s68
med = lambda x: float(np.median(x))
ROWS = ["plain", "removal", "lut_eta", "lut_eta_c", "fix", "fix_last", "fixE", "fixrm", "nn3"]
LAB = dict(plain="plain fit", removal="plain + 1 hit removed (chi2 rule)", lut_eta="plain + |eta| LUT (20 bins)", lut_eta_c="plain + (|eta|, c) LUT (10 x 8)", fix="fixed fit (field)",
           fix_last="fixed fit, correction in step 2 only", fixE="fixed fit + energy-loss term", fixrm="fixed fit + 1 hit removed", nn3="plain + NN3 (5 seeds mean)")
COL = dict(plain="black", removal="#999999", lut_eta="#E69F00", lut_eta_c="#CC79A7", fix="#0072B2", fix_last="#56B4E9", fixE="#56B4E9", fixrm="#009E73", nn3="#D55E00")
tr = np.load(M / "data" / "train_disp.npz")
NTR = 43658


def lut1(x, e, nb=20):
    ed = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)[1:-1]))
    ix = np.searchsorted(ed, x)
    tab = np.array([np.median(e[ix == k]) for k in range(len(ed) + 1)])
    return lambda xs: tab[np.searchsorted(ed, xs)]


def lut2(x1, x2, e, n1=10, n2=8):
    e1 = np.unique(np.quantile(x1, np.linspace(0, 1, n1 + 1)[1:-1])); e2 = np.unique(np.quantile(x2, np.linspace(0, 1, n2 + 1)[1:-1]))
    i1, i2 = np.searchsorted(e1, x1), np.searchsorted(e2, x2)
    g = np.median(e)
    tab = np.full((len(e1) + 1, len(e2) + 1), g)
    for a in range(len(e1) + 1):
        for b in range(len(e2) + 1):
            m = (i1 == a) & (i2 == b)
            if m.sum() >= 20:
                tab[a, b] = np.median(e[m])
    return lambda y1, y2: tab[np.searchsorted(e1, y1), np.searchsorted(e2, y2)]


trr = np.load(HERE / "data" / "fit_train_disp_reco.npz")
trok = trr["ok"] & np.isfinite(trr["e"]).all(1)
tr_eta, tr_c = np.abs(np.arcsinh(trr["p"][:, 4])), -trr["p"][:, 0] / K


def build(t):
    j = PAR.index(t)
    ds = EV.SET[t]
    d = np.load(M / "data" / f"{ds}.npz")
    fr, fx = np.load(HERE / "data" / f"fit_{ds}_reco.npz"), np.load(HERE / "data" / f"fix_{ds}_reco.npz")
    e = {"plain": fr["e"][:, j], "removal": fr["e_rm"][:, j], "fix": fx["e_fix"][:, j], "fix_last": fx["e_last"][:, j], "fixE": fx["e_fixE"][:, j], "fixrm": fx["e_fixrm"][:, j]}
    ef, cf = np.abs(np.arcsinh(fr["p"][:, 4])), -fr["p"][:, 0] / K
    e["lut_eta"] = e["plain"] - lut1(tr_eta[trok], trr["e"][trok, j])(ef)
    e["lut_eta_c"] = e["plain"] - lut2(tr_eta[trok], tr_c[trok], trr["e"][trok, j])(ef, cf)
    r0 = np.load(M / "runs" / f"0_{t}_16x16_lr0.003_s1.npz")["test_e"].astype(np.float64)
    fs = sorted(glob.glob(str(M / "runs" / f"3_{t}_16x16_lr0.003_s*.npz")))
    nn = np.stack([np.load(f)["test_nn3"].astype(np.float64) for f in fs])
    fin = np.isfinite(r0) & np.isfinite(e["plain"])
    parity = float(np.abs(r0[fin] - e["plain"][fin]).max() / s68(r0))
    e["nn3"] = r0 + nn.mean(0)
    single = [s68((r0 + nn[k])[halfB[t]]) for k in range(len(nn))] if False else None
    return d, e, nn, r0, parity, len(fs), json.load(open(fs[0][:-4] + ".json"))


def wtl(d, e, row, half, rng):
    cnt = dict(W=0, T=0, L=0)
    for g in EV.REG:
        for b in range(len(EV.BINS)):
            m = EV.cell_mask(d, g, b) & half
            if m.sum() < 20:
                cnt["T"] += 1
                continue
            cnt[EV.verdict(EV.boot(e[row][m], e["plain"][m], rng))] += 1
    return cnt


def sw(x):
    return np.diff(np.percentile(x, [15.87, 84.13], axis=-1), axis=0)[0] / 2


OUT = dict(meta=dict(date="2026-12-02", units=UNIT, seeds_nn3="5 (mean of the 5 per-track corrections)", half="B = rng(11).permutation(12126)[6063:] for all parameters", boot_cells=400, boot_share=1000,
                     rows=LAB), params={}, profiles={})
N = 12126
permB = np.sort(np.random.default_rng(11).permutation(N)[N // 2:])
half = np.zeros(N, bool)
half[permB] = True
nnj = {}
for t in PAR:
    d, e, nn, r0, parity, nseed, rj = build(t)
    valid = np.all([np.isfinite(e[r]) for r in ROWS], 0) & np.isfinite(r0)
    hv = half & valid
    rng = np.random.default_rng(5)
    res = dict(dataset=EV.SET[t], n_tracks_all=int(valid.sum()), n_tracks_halfB=int(hv.sum()), n_excluded_nonfinite=int((~valid).sum()), parity_plain_vs_run_max_abs_over_s68=parity, n_nn3_seeds=nseed,
               nn3_mults=rj["mults"], rows={})
    ix = rng.integers(0, hv.sum(), (1000, hv.sum()))
    sB = {r: e[r][hv] for r in ROWS}
    nv = int(valid.sum())
    ixa = np.random.default_rng(6).integers(0, nv, (1000, nv))  # all valid test tracks: nothing is fitted on them, so they are a valid sample
    sA = {r: e[r][valid] for r in ROWS}
    bsA = {r: sw(sA[r][ixa]) for r in ROWS}
    bs = {r: sw(sB[r][ix]) for r in ("plain", "nn3")}
    for r in ROWS:
        cnt = wtl(d, e, r, hv, np.random.default_rng(5)) if r != "plain" else None
        bsr = sw(sB[r][ix]) if r not in bs else bs[r]
        gain = bs["plain"] - bsr
        ngain = bs["plain"] - bs["nn3"]
        row = dict(label=LAB[r], s68_all=s68(e[r][valid]), s68_halfB=s68(sB[r]), median_all=med(e[r][valid]), median_halfB=med(sB[r]), WTL=cnt,
                   s68_halfB_by_pt={b: s68(e[r][hv & (d["pt"] >= EV.PT[i]) & (d["pt"] < EV.PT[i + 1])]) for i, b in enumerate(EV.BINS)},
                   s68_halfB_by_region={g: s68(e[r][hv & EV.REG[g](d["eta"])]) for g in EV.REG},
                   median_halfB_by_pt={b: med(e[r][hv & (d["pt"] >= EV.PT[i]) & (d["pt"] < EV.PT[i + 1])]) for i, b in enumerate(EV.BINS)})
        if r != "plain":
            sp = s68(sB["plain"]) - s68(sB[r])
            sn = s68(sB["plain"]) - s68(sB["nn3"])
            row["gain_vs_plain_halfB"] = sp
            row["share_of_nn3_gain_halfB"] = sp / sn if sn != 0 else None
            if abs(sn) > 0:
                sh = (gain / ngain)[ngain != 0]
                row["share_of_nn3_gain_halfB_ci95"] = [float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))]
            row["share_of_nn3_gain_all"] = (s68(e["plain"][valid]) - s68(e[r][valid])) / (s68(e["plain"][valid]) - s68(e["nn3"][valid]))
            shA = ((bsA["plain"] - bsA[r]) / (bsA["plain"] - bsA["nn3"]))
            row["share_of_nn3_gain_all_ci95"] = [float(np.percentile(shA, 2.5)), float(np.percentile(shA, 97.5))]
            row["share_of_nn3_gain_all_frac_resamples_beating_nn3"] = float(np.mean(bsA[r] < bsA["nn3"]))
            row["gain_halfB_ci95"] = [float(np.percentile(gain, 2.5)), float(np.percentile(gain, 97.5))]
        res["rows"][r] = row
    res["nn3_single_seed_s68_halfB"] = [s68((r0 + nn[k])[hv]) for k in range(len(nn))]
    res["median_nn3_correction_all"] = med(nn.mean(0)[valid])
    OUT["params"][t] = res
    # profiles on half B: median and s68 per |eta| bin; d0, phi also per signed c bin
    pr = dict(abseta_bins=EB, n=[int((hv & (d["eta"] >= lo) & (d["eta"] < hi)).sum()) for lo, hi in EB])
    for r in ROWS:
        pr[r] = dict(median=[med(e[r][hv & (d["eta"] >= lo) & (d["eta"] < hi)]) for lo, hi in EB], s68=[s68(e[r][hv & (d["eta"] >= lo) & (d["eta"] < hi)]) for lo, hi in EB])
    cb = [-.55, -.3, -.15, -.06, 0, .06, .15, .3, .55]
    for nm, rg in (("forward_abseta_gt_1.6", d["eta"] > 1.6), ("barrel_abseta_lt_0.6", d["eta"] < 0.6)):
        pr["c_" + nm] = dict(c_bins=cb, c_mean=[med(d["c_t"][hv & rg & (d["c_t"] >= lo) & (d["c_t"] < hi)]) if (hv & rg & (d["c_t"] >= lo) & (d["c_t"] < hi)).sum() else None for lo, hi in zip(cb[:-1], cb[1:])],
                             n=[int((hv & rg & (d["c_t"] >= lo) & (d["c_t"] < hi)).sum()) for lo, hi in zip(cb[:-1], cb[1:])],
                             **{r: [med(e[r][hv & rg & (d["c_t"] >= lo) & (d["c_t"] < hi)]) if (hv & rg & (d["c_t"] >= lo) & (d["c_t"] < hi)).sum() else None for lo, hi in zip(cb[:-1], cb[1:])] for r in ROWS})
    OUT["profiles"][t] = pr
    if t in ("d0", "phi"):  # medians for c below / above +-0.043 GeV^-1 in three |eta| regions, all valid test_disp tracks (problem 3 of the verifier)
        cm = {}
        for nm, rg in (("abseta_lt_0.6", d["eta"] < 0.6), ("0.6_le_abseta_lt_1.6", (d["eta"] >= 0.6) & (d["eta"] < 1.6)), ("abseta_ge_1.6", d["eta"] >= 1.6), ("all", d["eta"] >= 0)):
            lo_, hi_ = valid & rg & (d["c_t"] < -0.043), valid & rg & (d["c_t"] > 0.043)
            cm[nm] = dict(n_c_below=int(lo_.sum()), n_c_above=int(hi_.sum()), **{r: [float(med(e[r][lo_])), float(med(e[r][hi_]))] for r in ROWS})
        sdd = np.load(HERE / "data" / "fit_test_disp_sim.npz")["e"][:, 0 if t == "d0" else 2]; sfx = np.load(HERE / "data" / "fix_test_disp_sim.npz")["e_fix"][:, 0 if t == "d0" else 2]
        for nm, rg in (("abseta_lt_0.6", d["eta"] < 0.6), ("0.6_le_abseta_lt_1.6", (d["eta"] >= 0.6) & (d["eta"] < 1.6)), ("abseta_ge_1.6", d["eta"] >= 1.6)):
            lo_, hi_ = rg & (d["c_t"] < -0.043), rg & (d["c_t"] > 0.043)
            cm[nm]["sim_plain"] = [float(np.nanmedian(sdd[lo_])), float(np.nanmedian(sdd[hi_]))]; cm[nm]["sim_fix"] = [float(np.nanmedian(sfx[lo_])), float(np.nanmedian(sfx[hi_]))]
        OUT.setdefault("c_odd_by_eta_region", {})[t] = dict(unit=UNIT[t], note="median error for true c below -0.043 / above +0.043 GeV^-1; all valid tracks of " + EV.SET[t], regions=cm)
    nnj[t] = (d, e, hv)
    print(t, {r: (round(res["rows"][r]["s68_halfB"], 4), res["rows"][r].get("share_of_nn3_gain_halfB")) for r in ROWS}, "parity", parity, flush=True)

# DSP (estimates: multiplications x 22 / 108, as make_table.nets_dsp; the fit = 392, + 1 removal step = 587 - 392 = 195 from reco-study/lin.json cost['lower'])
n3 = OUT["params"]["pt"]["nn3_mults"]
n3m = sum(n3.values()) if isinstance(n3, dict) else n3
fixm = 2 * (6 * 6 + 6)
OUT["dsp"] = dict(plain_fit=392, nn3_16x16=int(math.ceil(n3m * 22 / 108)), field_fix_two_steps_extra_estimate=int(math.ceil(fixm * 22 / 108)), field_fix_step2_only_extra_estimate=int(math.ceil(fixm / 2 * 22 / 108)),
                  one_hit_removal_extra=195, note="field fix per step: 6 hits x (1 table interpolation of Gam, 5 multiplications: Gam(z) - Gam(z0) - tanl s F(z0), / tanl^2, x kappa0, x 2 for the normal vector; sin/cos of the track direction at the hit are in the Gauss-Newton step already) + 6 per track = 42 multiplications per step (estimate, not synthesised; the F, Gam tables: 2 x about 40 entries); energy-loss term about 6 more per step")
OUT["field_table"] = json.load(open(HERE / "field_table.json"))
OUT["hyp"] = json.load(open(HERE / "hyp.json"))
OUT["eloss"] = json.load(open(HERE / "eloss.json"))
json.dump(OUT, open(HERE / "bias.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------ plots
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False})
show = ["plain", "lut_eta", "fix", "fixrm", "nn3"]
xc = [0.5 * (lo + hi) for lo, hi in EB]
fig, ax = plt.subplots(2, 5, figsize=(13, 5.2), sharex=True)
for k, t in enumerate(PAR):
    pr = OUT["profiles"][t]
    for r in show:
        ax[0, k].plot(xc, pr[r]["median"], "o-", ms=3, lw=1, color=COL[r], label=LAB[r])
        ax[1, k].plot(xc, pr[r]["s68"], "o-", ms=3, lw=1, color=COL[r])
    ax[0, k].axhline(0, color="#bbb", lw=.6)
    ax[0, k].set_title(f"{t} ({UNIT[t]}), {EV.SET[t]}")
    ax[0, k].set_ylabel("median error"); ax[1, k].set_ylabel("1 sigma"); ax[1, k].set_xlabel("true |eta|")
ax[0, 0].legend(frameon=False, loc="best")
fig.suptitle("Held-out half B of the test tracks (6,063): median error and 1 sigma (P84.13 - P15.87)/2 per true |eta| bin", fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "plots" / "profiles.pdf"); plt.close(fig)

fig, ax = plt.subplots(2, 2, figsize=(8.5, 5.4))
for col, (rg, nm) in enumerate((("forward_abseta_gt_1.6", "|eta| > 1.6"), ("barrel_abseta_lt_0.6", "|eta| < 0.6"))):
    for row_, t in enumerate(("d0", "phi")):
        a_ = ax[row_, col]
        pr = OUT["profiles"][t]["c_" + rg]
        xs = [x if x is not None else np.nan for x in pr["c_mean"]]
        for r in ["plain", "lut_eta_c", "fix", "fixE", "nn3"]:
            a_.plot(xs, [v if v is not None else np.nan for v in pr[r]], "o-", ms=3, lw=1, color=COL[r], label=LAB[r])
        a_.axhline(0, color="#bbb", lw=.6); a_.set_title(f"{t} ({UNIT[t]}), true {nm}, half B"); a_.set_xlabel("true c (1/GeV)"); a_.set_ylabel("median error")
ax[0, 0].legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(HERE / "plots" / "codd.pdf"); plt.close(fig)

H = OUT["hyp"]
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
a = H["a_field"]["test_disp"]
for key, lab, c_, ls in (("pt_median_err_reco_plain", "reco hits, plain fit", "black", "-"), ("pt_median_err_sim_plain", "sim hits, plain fit", "#E69F00", "--"), ("pt_median_err_reco_fix", "reco hits, fixed fit", "#0072B2", "-"), ("pt_median_err_sim_fix", "sim hits, fixed fit", "#56B4E9", "--")):
    ax[0].plot(xc, a[key], "o" + ls, ms=3, lw=1, color=c_, label=lab)
ax[0].axhline(0, color="#bbb", lw=.6); ax[0].set_xlabel("true |eta|"); ax[0].set_ylabel("median pT error (% of pT)"); ax[0].legend(frameon=False); ax[0].set_title("(a) pT error vs |eta|, test_disp")
tb = H["a_field"]["triples_B_eff"]; ft = H["a_field"]["field_table"]
ax[1].plot(tb["mean_abs_z_cm"], tb["B_eff_T"], "o", color="black", label="consecutive sim-hit triples (train)")
zz = np.linspace(0, 230, 100); co = ft["coef"]
ax[1].plot(zz, 3.811 * (1 + sum(c * (zz / 100) ** (2 * (j + 1)) for j, c in enumerate(co))), color="#0072B2", label="calibrated beta(|z|), 3 coefficients")
ax[1].set_xlabel("|z| (cm)"); ax[1].set_ylabel("B_eff (T) = 3.811 T x curvature ratio"); ax[1].legend(frameon=False); ax[1].set_title("(a) effective bending field")
b = H["b_eloss"]["barrel_abseta_lt_0.6_sim_plain_fit"]["bins"]
x = np.array([q["inv_pt_mean"] for q in b]); y = np.array([q["pt_median_err"] for q in b]); se = np.array([q["pt_median_err_se"] for q in b])
ax[2].errorbar(x, y, se, fmt="o", color="black", ms=3, label="sim hits, plain fit, |eta| < 0.6")
fit = H["b_eloss"]["pt_err_vs_inv_pt_fit"]
xx = np.linspace(0, 0.42, 10); ax[2].plot(xx, fit["a"] + fit["b_pct_GeV"] * xx, color="#D55E00", label=f"a + b/pT, b = {fit['b_pct_GeV']:.2f} % GeV")
ax[2].set_xlabel("1 / pT (1/GeV)"); ax[2].set_ylabel("median pT error (% of pT)"); ax[2].legend(frameon=False); ax[2].set_title("(b) energy loss")
sub = H["e_outliers"]["s68_by_subset"]
labs = ["with outlier hit", "without"]
x0 = np.arange(2)
for k, (key, col) in enumerate((("plain", "black"), ("chi2_removal", "#999999"), ("sim_hits", "#E69F00"))):
    ax[3].bar(x0 + 0.27 * (k - 1), [sub["tracks_with_outlier_hit"][key][4], sub["tracks_without_outlier_hit"][key][4]], 0.27, color=col, label=key.replace("_", " "))
ax[3].set_xticks(x0, labs); ax[3].set_ylabel("eta 1 sigma (1e-4)"); ax[3].set_yscale("log"); ax[3].legend(frameon=False); ax[3].set_title("(e) eta, test_prompt: outlier = hit beyond 3 sigma of its sim hit")
fig.tight_layout(); fig.savefig(HERE / "plots" / "hyp.pdf"); plt.close(fig)
print("done")
