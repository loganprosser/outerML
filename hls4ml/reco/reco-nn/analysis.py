"""reco-nn step 5: paired bootstrap over the 12,126 test tracks (400 resamples, same tracks for both estimators) of the ratio of 1 sigma
resolutions (ensemble of the 3 seeds of the chosen lr, test_errors.npz) and the hold-out NLL per input set; writes analysis.json and tables.md.
ratio = 1 sigma(net) / 1 sigma(fit + LUT, class errors FPGA view); rows with the mean and the standard deviation over resamples."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "results.json"))
E = np.load(HERE / "test_errors.npz")
T5 = ["d0", "z0", "phi", "pt", "eta"]
SETS = ["fit", "fit+sum", "fit+res", "fit+feat", "all"]
SIZES = [s for s in ("8x8", "16x16", "32x32", "256x128") if s in R["nets"]]
UN = dict(d0="um", z0="um", phi="mrad", pt="%", eta="1e-4")
s68 = lambda e: np.diff(np.percentile(e, [15.87, 84.13]), axis=-1)[..., 0] / 2
rng = np.random.default_rng(1)
B = 400
idx = rng.integers(0, 12126, (B, 12126))


def boot(e):
    return np.array([s68(e[i]) for i in idx])


out = {}
for t in T5:
    fit = boot(E[f"fit_lut|{t}"])
    nolut = boot(E[f"fit_nolut|{t}"])
    out[t] = {"fit_lut_s68": [float(s68(E[f"fit_lut|{t}"])), float(fit.std())]}
    for z in SIZES:
        for s in SETS:
            e = E[f"{z}|{s}|{t}"]
            b = boot(e)
            out[t][f"{z}|{s}"] = dict(s68=float(s68(e)), vs_fit_lut=[float(np.mean(b / fit)), float(np.std(b / fit))],
                                      vs_fit_nolut=[float(np.mean(b / nolut)), float(np.std(b / nolut))])
        a, r_ = boot(E[f"{z}|all|{t}"]), boot(E[f"{z}|fit+res|{t}"])
        f_ = boot(E[f"{z}|fit|{t}"])
        out[t][f"{z}|all_vs_fit+res"] = [float(np.mean(a / r_)), float(np.std(a / r_))]  # gain of the hit characteristics
        out[t][f"{z}|all_vs_fit"] = [float(np.mean(a / f_)), float(np.std(a / f_))]
    print(t, "done", flush=True)
# hold-out NLL (mean over seeds of the chosen lr), in the robust-scaled units of the target
nll = {z: {s: {t: R["nets"][z][s][t]["hold_nll"] for t in T5} for s in SETS} for z in SIZES}
json.dump(dict(bootstrap=out, hold_nll=nll), open(HERE / "analysis.json", "w"), indent=1)

# ---- tables.md
FIT = "fit + LUT (class errors, FPGA view)"
L = []
w = L.append
w("# reco-nn tables (12,126 muon test tracks; z0 on prompt copies, the rest on displaced copies)\n")
w("1 sigma = (P84.13 - P15.87)/2 of estimate - truth. d0, z0 in um; phi in mrad; pT = pT_est/pT_true - 1 in %; eta in 1e-4. Nets: mean of the 3 per-seed 1 sigma, lr chosen by hold-out NLL.\n")
w("## 1. All tracks: 1 sigma and ratio to the fit + LUT (class errors, FPGA view)\n")
w("| size (DSP of the full-input net) | inputs | " + " | ".join(f"{t} [{UN[t]}]" for t in T5) + " |")
w("|---|---|" + "---|" * 5)
bl = R["baselines"]
for k, lab in ((FIT, "fit + LUT (class errors, FPGA view)"), ("fit (class errors, no LUT)", "fit, no LUT"), ("fit + LUT (stated errors)", "fit + LUT (stated errors)"),
               ("Cramer-Rao, class errors + scattering (new)", "Cramer-Rao, class errors + scattering (new)"),
               ("Cramer-Rao, calibrated stated errors + scattering (old)", "Cramer-Rao, calibrated stated errors + scattering (old)"), ("sim-hit nets (old deck)", "sim-hit nets (old deck)")):
    w(f"| {lab} | | " + " | ".join(f"{bl[t][k]['all']:.4g}" for t in T5) + " |")
for z in SIZES:
    for s in SETS:
        n = R["nets"][z][s]["d0"]
        w(f"| {z} ({n['dsp']} DSP) | {s} ({n['n_in']}) | " + " | ".join(f"{R['nets'][z][s][t]['mean3']['all']:.4g} ({R['nets'][z][s][t]['mean3']['all'] / bl[t][FIT]['all']:.3f})" for t in T5) + " |")
w("\nThe number in brackets is the ratio to fit + LUT. Paired-bootstrap standard deviation of such a ratio on 12,126 tracks: see section 2.\n")
w("## 2. Paired bootstrap of the ratio to fit + LUT (ensemble of 3 seeds), all tracks: mean +- sd\n")
w("| size | inputs | " + " | ".join(T5) + " |")
w("|---|---|" + "---|" * 5)
for z in SIZES:
    for s in SETS:
        w(f"| {z} | {s} | " + " | ".join("%.3f +- %.3f" % tuple(out[t][f"{z}|{s}"]["vs_fit_lut"]) for t in T5) + " |")
w("\nGain of the hit characteristics themselves (net with residuals + characteristics / net with residuals only; < 1 means they help):\n")
w("| size | " + " | ".join(T5) + " |")
w("|---|" + "---|" * 5)
for z in SIZES:
    w(f"| {z} | " + " | ".join("%.3f +- %.3f" % tuple(out[t][f"{z}|all_vs_fit+res"]) for t in T5) + " |")
w("\n## 3. By group, best-DSP-per-gain configurations (ratio of 3-seed mean 1 sigma to fit + LUT)\n")
GR = ["all", "barrel", "pT 0-30", "pT 30-65", "pT 65-100", "pT 100-135", "pT 135-inf"]
for z, s in (("8x8", "fit"), ("16x16", "all"), ("256x128", "all")):
    w(f"### {z}, inputs `{s}`\n")
    w("| target | " + " | ".join(GR) + " |")
    w("|---|" + "---|" * len(GR))
    for t in T5:
        w(f"| {t} [{UN[t]}] fit + LUT | " + " | ".join(f"{bl[t][FIT][g]:.4g}" for g in GR) + " |")
        w(f"| {t} net | " + " | ".join(f"{R['nets'][z][s][t]['mean3'][g]:.4g} ({R['nets'][z][s][t]['mean3'][g] / bl[t][FIT][g]:.3f})" for g in GR) + " |")
    w("")
w("## 4. Fixed point (ap_fixed 18/18/20 bits, integer bits from the hold-out) vs float, all tracks, ratio to fit + LUT\n")
w("| size | inputs | " + " | ".join(T5) + " |")
w("|---|---|" + "---|" * 5)
for z in SIZES:
    for s in R["fixed"].get(z, {}):
        if R["fixed"][z][s]:
            w(f"| {z} | {s} float / fixed | " + " | ".join(f"{R['nets'][z][s][t]['mean3']['all'] / bl[t][FIT]['all']:.3f} / {R['fixed'][z][s][t]['mean3']['all'] / bl[t][FIT]['all']:.3f}" for t in T5) + " |")
w("\n## 5. Cost (DSP = multiplies per track x 22 / 108; inputs counted as all columns of the set)\n")
w("| size | " + " | ".join(f"{s} ({R['nets'][SIZES[0]][s]['d0']['n_in']} in)" for s in SETS) + " |")
w("|---|" + "---|" * len(SETS))
for z in SIZES:
    w(f"| {z} | " + " | ".join(f"{R['nets'][z][s]['d0']['dsp']} DSP, {R['nets'][z][s]['d0']['macs']} MAC" for s in SETS) + " |")
w("\n## 6. Hold-out NLL (robust-scaled target units; lower is better) of the chosen lr, mean over 3 seeds\n")
w("| size | inputs | " + " | ".join(T5) + " |")
w("|---|---|" + "---|" * 5)
for z in SIZES:
    for s in SETS:
        w(f"| {z} | {s} | " + " | ".join(f"{nll[z][s][t]:.4f}" for t in T5) + " |")
(HERE / "tables.md").write_text("\n".join(L))
print("wrote tables.md, analysis.json")
