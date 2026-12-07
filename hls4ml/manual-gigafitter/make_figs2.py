"""manual-gigafitter follow-up (followup.tex) figures, 6.4 in wide; needs matplotlib (cluster: bash run.sh make_figs2.py)
field: (a) effective bending field from consecutive sim-hit triples (training tracks) and the 3-coefficient model of bias/field.py;
       (b) median pT error against |eta| of the plain fit and the field-corrected fit, reco and sim hits (bias/bias.json hyp.a_field, test_disp)
stubs: 1 sigma against pT on the official L1 stubs (gun17, all |eta|) for the official KF, improved KF + LUT, gigafit + Lorentz + LUT,
       gigafit + net (one net, mean over 5 seeds) and the Cramer-Rao limit (stubs/results_g17.json, results_nets_g17.json)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
HERE = Path(__file__).resolve().parent
(HERE / "plots").mkdir(exist_ok=True)


def field():
    B = json.load(open(HERE / "bias" / "bias.json"))
    tr, ft, a = B["hyp"]["a_field"]["triples_B_eff"], B["field_table"], B["hyp"]["a_field"]["test_disp"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.5))
    a1.plot(tr["mean_abs_z_cm"], tr["B_eff_T"], "ko", ms=3, label="sim-hit triples (training tracks)")
    z = np.linspace(0, 270, 200)
    beta = sum(c * (np.minimum(z, 270) / 100) ** (2 * (j + 1)) for j, c in enumerate(ft["coef"]))
    a1.plot(z, 3.811 * (1 + beta), "-", color="#1b9e77", lw=1.2, label="model in the fit (3 coefficients)")
    a1.axhline(3.811, color="0.5", lw=0.8, ls="--", label="uniform field of the plain fit")
    a1.axvspan(225, 270, color="0.92", lw=0)
    a1.set_xlabel(r"$|z|$ [cm]")
    a1.set_ylabel(r"effective $B$ [T]")
    a1.set_title(r"(a) bending field along the track")
    a1.legend(loc="lower left", frameon=False)
    a1.grid(alpha=0.25)
    x = [0.5 * (lo + hi) for lo, hi in a["abseta_bins"]]
    for k, lab, st in (("reco_plain", "plain fit, reco hits", "k-o"), ("sim_plain", "plain fit, sim hits", "k--s"),
                       ("reco_fix", "corrected field, reco hits", "-o"), ("sim_fix", "corrected field, sim hits", "--s")):
        kw = dict(color="#1b9e77") if "fix" in k else {}
        a2.plot(x, a[f"pt_median_err_{k}"], st, ms=3, lw=1, label=lab, **kw)
    a2.axhline(0, color="k", lw=0.5)
    a2.set_xlabel(r"true $|\eta|$")
    a2.set_ylabel(r"median $p_T$ error [% of $p_T$]")
    a2.set_title(r"(b) $p_T$ bias, test tracks (%s)" % f"{a['n']:,}")
    a2.legend(loc="upper left", frameon=False)
    a2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "field.pdf")


def stubs():
    G = json.load(open(HERE / "stubs" / "results_nets_g17.json"))
    bins = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
    rows = [("official KF", "official Kalman filter", "k", "o-"), ("improved KF + LUT", "improved Kalman filter + LUT", "#d95f02", "s-"),
            ("gigafit + Lorentz + LUT", "gigafitter + Lorentz shift + LUT", "#7570b3", "^-"),
            ("NN123 16x16, one net (mean over seeds)", "gigafitter + all three, one net", "#e7298a", "D-"),
            ("Cramer-Rao limit (L4m)", "Cramér-Rao reference", "0.5", "--")]
    fig, axs = plt.subplots(1, 4, figsize=(6.4, 2.6))
    for ax, (mode, t, lab) in zip(axs, (("beam", "pt", r"$p_T$ [% of $p_T$]"), ("beam", "z0", r"$z_0$ [mm]"), ("beam", "phi", r"$\phi$ [mrad]"),
                                         ("free", "d0", r"$d_0$ [$\mu$m]"))):
        for key, name, col, st in rows:
            s = G[mode]["sigma"].get(key)
            if s is None:
                continue
            ax.plot(range(len(bins)), [s[f"{t}|all|{b}"] for b in bins], st, color=col, ms=2.5, lw=1, label=name)
        ax.set_yscale("log")
        ax.set_xticks(range(len(bins)), ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", "135+"], fontsize=5.5, rotation=60)
        ax.set_xlabel(r"true $p_T$ [GeV]")
        ax.set_title(r"1$\sigma$ " + lab)
        ax.grid(alpha=0.25, which="both")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(HERE / "plots" / "stubs.pdf")


if __name__ == "__main__":
    field()
    stubs()
