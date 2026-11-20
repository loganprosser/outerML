"""Figure for 'reco final - fall26.pptx', step 6: the error the fit is given along the coarse direction of a hit (along the strip),
for one 2S strip, two overlapping 2S strips as two points or as their intersection (box), and one PS macro-pixel. 1σ = length/√12;
two equal strips as points: 14.5 mm / √2; box: median intersection width 5.61 mm (barrel 2S pairs overlapping along the strip,
reco/reco-edges/report.md section B) / √12. Writes plots/box_widths.png.

Run from outerML (matplotlib):  python hls4ml/reco-final/boxwidths.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PS, S2 = "#0072B2", "#CC79A7"  # as sensors.py
R12 = 12 ** 0.5
ROWS = [("one 2S strip (5.03 cm long)", 50.25 / R12, S2),
        ("two overlapping 2S strips, as two points", 50.25 / R12 / 2 ** 0.5, S2),
        ("two overlapping 2S strips, as a box (median)", 5.61 / R12, S2),
        ("one PS macro-pixel (1.47 mm long)", 1.467 / R12, PS)]


def main():
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(11.45, 2.3), layout="constrained")
    for i, (name, s, c) in enumerate(ROWS):
        ax.barh(i, s, height=0.62, color=c, alpha=0.85)
        ax.text(s + 0.15, i, f"{s:.2f} mm" if s < 1 else f"{s:.1f} mm", va="center", fontsize=13, color="0.15")
    ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS])
    ax.invert_yaxis()
    ax.set_xlim(0, 20)
    ax.set_xticks(range(0, 17, 2))
    ax.set_xlabel("1σ error along the strip that the fit is given [mm]")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="x", ls=":", color="0.75")
    ax.set_axisbelow(True)
    ax.annotate("same centre:\nonly the weight changes", xy=(13.2, 1.5), xytext=(14.3, 1.5), va="center", fontsize=12, color="0.3",
                arrowprops=dict(arrowstyle="-[, widthB=1.6, lengthB=0.4", color="0.4", lw=1.2))
    fig.savefig(HERE / "plots" / "box_widths.png", dpi=240)
    print([(r[0], round(r[1], 3)) for r in ROWS])


if __name__ == "__main__":
    main()
