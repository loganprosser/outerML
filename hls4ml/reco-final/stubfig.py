"""Schematic for 'reco final - fall26.pptx': what an L1 stub is (a pT module: two sensors a few mm apart; the stub = the lower sensor's
cluster + the bend, the offset of the upper cluster from where a straight track from the beam line would cross) and the Lorentz shift
(the charge drifts sideways in the 3.8 T field, so the cluster sits off the true crossing; about 39 um in barrel 2S modules,
reco/kf-holistic/report.md). Not to scale. Writes plots/stub_schematic.png.

Run from outerML (matplotlib):  python hls4ml/reco-final/stubfig.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
PS, S2, ORANGE, INK = "#0072B2", "#CC79A7", "#D55E00", "#222222"
PITCH, GAP, TH = 1.0, 6.0, 1.0  # schematic units: strip pitch, sensor gap, sensor thickness


def sensor(ax, y, x0, x1, color, hit=None):
    ax.add_patch(Rectangle((x0, y), x1 - x0, TH, facecolor=color, alpha=0.18, edgecolor=color, lw=1.2))
    for k in range(int(x0), int(x1) + 1):
        ax.plot([k, k], [y + TH, y + TH + 0.25], color=color, lw=0.8)
    if hit is not None:
        ax.add_patch(Rectangle((hit - 0.5 * PITCH, y), PITCH, TH, facecolor=color, alpha=0.75, edgecolor=color))


def arrow(ax, a, b, color, text, xy, ha="left", style="<->"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, color=color, lw=1.8))
    ax.text(*xy, text, color=color, fontsize=12.5, ha=ha, va="center")


def main():
    plt.rcParams.update({"font.size": 12})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.2), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
    # left: the stub
    sensor(a, 0, -6, 6, PS, hit=0)
    sensor(a, GAP, -6, 6, PS, hit=3)
    a.plot([0, 0], [-1.5, GAP + TH + 1.2], "--", color="0.5", lw=1.3)
    a.text(0.25, -1.3, "straight from the beam line (high pT)", color="0.4", fontsize=11.5)
    a.plot([-0.5, 3.5], [-0.8, GAP + TH + 0.8], color=INK, lw=2.4)
    a.text(3.9, GAP + TH + 0.9, "track (low pT)", fontsize=12.5, color=INK)
    arrow(a, (0, GAP + TH + 0.6), (3, GAP + TH + 0.6), ORANGE, "bend ∝ 1/pT", (-0.3, GAP + TH + 1.55), ha="right")
    a.text(-6.2, TH / 2, "lower sensor", va="center", ha="right", fontsize=12)
    a.text(-6.2, GAP + TH / 2, "upper sensor", va="center", ha="right", fontsize=12)
    a.text(6.3, GAP / 2 + TH / 2, "a few mm", va="center", fontsize=11.5, color="0.4")
    a.set(xlim=(-11, 10), ylim=(-2, GAP + TH + 2.3), title="A stub: the lower cluster + the bend")
    a.axis("off")
    # right: the Lorentz shift
    sensor(b, 0, -4, 4, S2)
    b.plot([0, 0], [-1.2, TH + 1.6], color=INK, lw=2.4)
    b.text(0.2, TH + 1.5, "true crossing", fontsize=12)
    for y in (0.15, 0.45, 0.75):
        b.add_patch(FancyArrowPatch((0, y), (1.4, TH), arrowstyle="->", mutation_scale=10, color=S2, lw=1.2))
    b.add_patch(Rectangle((0.9, TH + 0.02), 1.0, 0.18, facecolor=S2, alpha=0.9))
    arrow(b, (0, -0.55), (1.4, -0.55), ORANGE, "Lorentz shift ≈ 40 µm (2S)", (1.7, -0.55))
    b.text(-4.3, TH / 2, "charge drifts\nsideways in\nthe 3.8 T field", fontsize=11, color="0.35", va="center")
    b.set(xlim=(-4.5, 7.8), ylim=(-1.6, TH + 2.3), title="The cluster sits off the crossing")
    b.axis("off")
    fig.text(0.995, 0.01, "not to scale", ha="right", fontsize=10, color="0.5")
    fig.savefig(HERE / "plots" / "stub_schematic.png", dpi=240)
    print("wrote", HERE / "plots" / "stub_schematic.png")


if __name__ == "__main__":
    main()
