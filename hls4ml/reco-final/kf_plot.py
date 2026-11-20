"""Figure for 'reco final - fall26.pptx': our fit against the official L1 Kalman filter on the SAME official stubs of the same muons
(hls4ml/reco/kf-compare/report.json; gun17: CMSSW_17_0_0, D121, ~40k muons, flat pT 2-200 GeV, no pileup). Official = the default
L1TrackTrigger collection l1tTTTracksFromTrackletEmulation (hybrid tracklet + floating-point KF); z0, phi, pT, eta from the prompt
4-parameter tracks (beam mode), d0 from the extended 5-parameter tracks (free mode). Ours: the hit-error-weighted fit W and W with
multiple-scattering kinks G, both without the robust hit removal. z0, phi, pT, eta also show the bit-accurate firmware KF (the
HYBRID_NEWKF chain: TM, DR, KF, TQ, TFP; 4-parameter only) from hls4ml/reco/kf-firmware/report.json, where all four rows are on its
common muons; d0 (no firmware d0) from kf-compare. Writes plots/kf_compare.png and prints the numbers.

Run from outerML (numpy + matplotlib):  python hls4ml/reco-final/kf_plot.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
R = json.loads((HERE.parent / "reco" / "kf-compare" / "report.json").read_text())
FW = json.loads((HERE.parent / "reco" / "kf-firmware" / "report.json").read_text())["rows"]
BINS = ("2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135")
LABEL = dict(d0="d0 [µm]", z0="z0 [mm]", phi="φ [mrad]", pt="pT [% of true pT]", eta="η [10⁻⁴]")
ROWS = (("official", "L1 Kalman filter, default (floating point)", "0.15", "-"), ("plain W", "our weighted fit", "#009E73", "--"),
        ("plain G", "our weighted fit + scattering", "#009E73", "-"))
FWROWS = (("firmware KF (bit-accurate)", "L1 Kalman filter, bit-accurate firmware", "0.55", ":"),
          ("official KF (float, default)", ROWS[0][1], *ROWS[0][2:]), ("plain W (ours)", *ROWS[1][1:]),
          ("plain G (ours, scattering)", *ROWS[2][1:]))


def series(mode, row, t, region="all"):
    if mode == "fw":  # the firmware study's common muons
        return [FW[f"{row}|{t}|{region}"][b] for b in BINS]
    r = R[mode]["rows"][row]
    return [r.get(f"{t}|{region}|{b}", np.nan) for b in BINS]


def main():
    plt.rcParams.update({"font.size": 12})
    fig, axs = plt.subplots(1, 5, figsize=(14.5, 3.9), layout="constrained")
    out = {}
    for ax, (t, mode) in zip(axs, (("z0", "fw"), ("phi", "fw"), ("pt", "fw"), ("eta", "fw"), ("d0", "free"))):
        out[t] = {}
        for row, name, color, ls in (FWROWS if mode == "fw" else ROWS):
            y = series(mode, row, t)
            out[t][row] = y
            ax.plot(range(len(BINS)), y, ls=ls, color=color, lw=2.2, marker="o", ms=4, label=name)
        ax.set_xticks(range(len(BINS)), ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", "≥135"], rotation=45, fontsize=10)
        ax.set(yscale="log", title=LABEL[t] + (" (5-param.)" if t == "d0" else ""), xlabel="true pT [GeV]")
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))  # plain numbers, not 2×10⁰; minor labels at 2, 3, 5 only
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5) else ""))
        ax.grid(True, which="both", ls=":", color="0.75")
        ax.set_axisbelow(True)
    axs[0].set_ylabel("1σ resolution")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=4, fontsize=11, loc="outside upper center")
    fig.savefig(PLOTS / "kf_compare.png", dpi=240)
    for t, rows in out.items():
        print(t, {k: [round(v, 4) for v in vs] for k, vs in rows.items()})
    (PLOTS / "kf_compare.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
