"""Figures on the two reco hit types for 'reco final - fall26.pptx': the cell each hit comes from and the uniform distribution
assumed inside it (sigma = width / sqrt 12, as in the ErrorMatrix video), where the two module types sit, and how many hits of each
the sample has. Hit type from each hit's own error matrix (CMSSW's stated covariance): long axis 0.42 mm = pixel-strip (PS)
macro-pixel, 14.5 mm = strip-strip (2S) strip; no other value occurs.
Sample: reco/reco-hits/reco_hits.npz, the 60,634 muon-gun tracks with >= 3 reco hits (lower sensor, one hit per radius band
[0, 30, 45, 60, 80, 100, 120) cm). Disk hit: |z| > 120 cm (reco-study/fits.py's Z_DISK).
Writes plots/sensors_cells.png, sensors_map.png, sensors_counts.png, plane_rz.png, plane_xy.png (the 73 GeV barrel muon of the
videos, side on and down the beam, same scale) and plots/sensors.json.

Run from outerML (numpy + matplotlib):  python hls4ml/reco-final/sensors.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
PS, S2 = "#0072B2", "#CC79A7"
Z_DISK, EDGES = 120.0, (0, 30, 45, 60, 80, 100, 120)
ETA_EDGES = np.round(np.arange(0, 2.81, 0.2), 2)

R = np.load(HERE.parent / "reco" / "reco-hits" / "reco_hits.npz")
ok = (R["reco"][:, :, 0] != -999).sum(1) >= 3
hit = (R["reco"][:, :, 0] != -999) & ok[:, None]
xyz, cov, eta = R["reco"].astype(float), R["cov"].astype(float), np.abs(R["truth"][:, 1])
C = np.stack([cov[..., 0], cov[..., 1], cov[..., 5], cov[..., 1], cov[..., 2], cov[..., 4], cov[..., 5], cov[..., 4], cov[..., 3]],
             -1).reshape(*cov.shape[:2], 3, 3)
sig = np.zeros((*hit.shape, 3))
sig[hit] = np.sqrt(np.maximum(np.linalg.eigvalsh(C[hit]), 0))  # cm, small to large
is_ps = hit & (sig[..., 2] < 0.1)
is_2s = hit & (sig[..., 2] >= 0.1)
r, az = np.hypot(xyz[..., 0], xyz[..., 1]), np.abs(xyz[..., 2])
disk = hit & (az > Z_DISK)
assert np.all(np.isin(np.round(1e4 * sig[hit][:, 2], -1), (420, 14510))), "a third hit type"
CELL = {k: dict(across=float(np.median(sig[m][:, 1])) * 12 ** 0.5, along=float(np.median(sig[m][:, 2])) * 12 ** 0.5)
        for k, m in (("ps", is_ps), ("2s", is_2s))}  # cm


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=240)
    plt.close(fig)


def arrow(ax, a, b, color="0.25"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>", mutation_scale=12, color=color, lw=1.4))


def cells():
    """the two lower-sensor cells, shaded where the particle may have crossed (uniform), the hit at the centre; the flat density"""
    plt.rcParams.update({"font.size": 12})
    fig = plt.figure(figsize=(12.5, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=(1, 1.25), hspace=0.35, wspace=0.18, left=0.03, right=0.98, top=0.9, bottom=0.11)
    for col, (key, color, name, cut) in enumerate((("ps", PS, "pixel-strip (PS) module: macro-pixel", False),
                                                   ("2s", S2, "strip-strip (2S) module: strip", True))):
        ax = fig.add_subplot(gs[0, col])
        w, L = 1e4 * CELL[key]["across"], 10 * CELL[key]["along"]  # µm, mm
        h, length = 0.5, (14.7 * 0.5 if not cut else 9.0)  # drawing units; the PS cell is to scale, the 2S strip is cut
        ax.add_patch(Rectangle((-length / 2, -h / 2), length, h, facecolor=color, alpha=0.28, edgecolor=color, lw=2))
        if cut:
            for x in (-length / 4 - 0.3, -length / 4 + 0.3):  # break marks: the strip is 558 times longer than wide
                ax.plot([x - 0.15, x + 0.15], [-h / 2 - 0.12, h / 2 + 0.12], color="white", lw=7, solid_capstyle="butt")
                ax.plot([x - 0.15, x + 0.15], [-h / 2 - 0.12, h / 2 + 0.12], color=color, lw=1.5)
        ax.plot(0, 0, "o", color="black", ms=6, zorder=5)
        ax.annotate("reco hit: the cell centre", (0, 0), (0.4, 0.95), textcoords="data", ha="left", fontsize=11,
                    arrowprops=dict(arrowstyle="-", color="0.3", lw=1))
        arrow(ax, (-length / 2, -h / 2 - 0.35), (length / 2, -h / 2 - 0.35))
        ax.text(0, -h / 2 - 0.5, f"along: {L:.2f} mm" if L < 10 else f"along: {L / 10:.2f} cm", ha="center", va="top")
        ax.annotate("", (length / 2 + 0.3, -h / 2), (length / 2 + 0.3, h / 2), arrowprops=dict(arrowstyle="|-|", color="0.25",
                    lw=1.4, mutation_scale=4))
        ax.text(length / 2 + 0.6, 0, f"across:\n{w:.0f} µm", ha="left", va="center")
        ax.set_title(name + ("  (length not to scale)" if cut else "  (to scale)"), fontsize=12.5, loc="left")
        ax.set_xlim(-length / 2 - 0.4, length / 2 + 2.0)
        ax.set_ylim(-1.25, 1.35)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.03, 0.985, "Shaded: where the particle may have crossed, every point equally likely. The reco hit is the cell centre.",
             fontsize=12.5, va="top", color="0.25")
    ax = fig.add_subplot(gs[1, 0])
    x = np.linspace(-0.75, 0.75, 601)
    ax.fill_between(x, 0, np.where(np.abs(x) <= 0.5, 1.0, 0.0), color="0.6", alpha=0.35, lw=0)
    ax.plot(x, np.where(np.abs(x) <= 0.5, 1.0, 0.0), color="0.2", lw=2)
    s = 12 ** -0.5
    for v in (-s, s):
        ax.plot([v, v], [0, 1.08], color="black", ls="--", lw=1.3)
    ax.annotate("", (-s, 1.12), (s, 1.12), arrowprops=dict(arrowstyle="<|-|>", color="black", lw=1.2))
    ax.text(0, 1.2, r"$\pm1\sigma = \pm\,w/\sqrt{12} = \pm 0.289\,w$", ha="center", va="bottom")
    ax.set(xlim=(-0.75, 0.75), ylim=(0, 1.45), yticks=[], xlabel="crossing point − cell centre  [cell width w]",
           xticks=[-0.5, -s, 0, s, 0.5], xticklabels=["−w/2", "−0.29w", "0", "+0.29w", "+w/2"])
    ax.set_title("assumed in each direction: uniform over the cell", fontsize=12.5, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    rows = [("", "width", "σ = width/√12"),
            ("PS across", f"{1e4 * CELL['ps']['across']:.0f} µm", f"{1e4 * CELL['ps']['across'] / 12 ** 0.5:.1f} µm"),
            ("PS along", f"{10 * CELL['ps']['along']:.2f} mm", f"{10 * CELL['ps']['along'] / 12 ** 0.5:.2f} mm"),
            ("2S across", f"{1e4 * CELL['2s']['across']:.0f} µm", f"{1e4 * CELL['2s']['across'] / 12 ** 0.5:.1f} µm"),
            ("2S along", f"{CELL['2s']['along']:.2f} cm", f"{CELL['2s']['along'] / 12 ** 0.5:.2f} cm"),
            ("through the sensor", "—", "0 (the sensor plane)")]
    ax.text(0, 1.02, r"$\sigma^2 = \frac{1}{w}\int_{-w/2}^{w/2} x^2\,dx = \frac{w^2}{12}$", transform=ax.transAxes, fontsize=16,
            va="center")
    for i, row in enumerate(rows):
        y = 0.8 - 0.13 * i
        for x0, cell in zip((0.0, 0.42, 0.68), row):
            ax.text(x0, y, cell, transform=ax.transAxes, fontsize=12.5, va="center", fontweight="bold" if i == 0 else None,
                    color=PS if row[0].startswith("PS") else S2 if row[0].startswith("2S") else "black")
    ax.plot([0, 1], [0.735, 0.735], transform=ax.transAxes, color="0.3", lw=0.8)
    ax.text(0, -0.02, "widths from each hit's stated error matrix (CMSSW), median over the sample", transform=ax.transAxes,
            fontsize=10, color="0.4")
    save(fig, "sensors_cells.png")


def where():
    """r against |z| of every reco hit, by type, with |eta| guide lines"""
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    rng = np.random.default_rng(0)
    for m, color, name in ((is_2s, S2, "strip-strip (2S)"), (is_ps, PS, "pixel-strip (PS)")):
        i = np.flatnonzero(m.ravel())
        i = rng.choice(i, min(len(i), 40000), replace=False)
        ax.scatter(az.ravel()[i], r.ravel()[i], s=1.2, color=color, alpha=0.5, lw=0, rasterized=True)
        ax.scatter([], [], s=40, color=color, label=f"{name}: {int(m.sum()):,} hits")
    for e in (0.9, 1.6, 2.4):
        z_end = 125 * np.sinh(e)
        ax.plot([0, z_end], [0, 125], color="0.45", ls="--", lw=1)
        ax.text(min(z_end, 285) + 2 if z_end < 285 else 285, 125 if z_end < 285 else 285 / np.sinh(e), f"|η| = {e}",
                color="0.35", fontsize=11, va="bottom" if z_end < 285 else "center")
    ax.axvline(Z_DISK, color="0.75", lw=1)
    ax.text(Z_DISK + 2, 2, "barrel | disks", color="0.4", fontsize=10.5)
    ax.set(xlim=(0, 300), ylim=(0, 130), xlabel="|z| [cm]", ylabel="r [cm]")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", markerscale=1, frameon=True, framealpha=0.95)
    ax.set_title(f"Where the reco hits are: {int(ok.sum()):,} muon tracks, lower sensor, one hit per radius band "
                 f"(40,000 drawn of each type)", fontsize=12.5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "sensors_map.png")


def counts():
    """hits per radius band by type and barrel/disk; mean hits per track against |eta|"""
    plt.rcParams.update({"font.size": 12})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=(1, 1.15), wspace=0.28))
    band = np.searchsorted(EDGES[1:], r, side="right")
    names = [f"{lo}–{hi}" if lo else f"<{hi}" for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    bottom = np.zeros(6)
    parts = ((is_ps & ~disk, PS, None, "PS, barrel"), (is_ps & disk, PS, "///", "PS, disk"),
             (is_2s & ~disk, S2, None, "2S, barrel"), (is_2s & disk, S2, "///", "2S, disk"))
    for m, color, hatch, name in parts:
        n = np.array([(m & (band == k)).sum() for k in range(6)])
        k = n > 0  # an empty bar would still draw its outline
        a.bar(np.arange(6)[k], n[k] / 1e3, bottom=bottom[k] / 1e3, color=color, alpha=0.85 if hatch is None else 0.35, hatch=hatch,
              edgecolor="white" if hatch is None else color, lw=0.8, label=f"{name}: {int(m.sum()):,}")
        bottom += n
    a.set(xlabel="radius band [cm]", ylabel="reco hits [thousands]", ylim=(0, 82), xticks=np.arange(6), xticklabels=names)
    a.tick_params(axis="x", labelsize=10.5)
    a.legend(fontsize=10.5, loc="upper right", ncol=2)
    a.set_title("Hits per radius band", fontsize=12.5, loc="left")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(True, axis="y", ls=":", color="0.68")
    a.set_axisbelow(True)
    mid = (ETA_EDGES[:-1] + ETA_EDGES[1:]) / 2
    for m, color, name in ((is_ps, PS, "PS"), (is_2s, S2, "2S"), (hit, "0.3", "all")):
        y = [m[ok & (eta >= lo) & (eta < hi)].sum(1).mean() if (ok & (eta >= lo) & (eta < hi)).any() else np.nan
             for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:])]
        b.plot(mid, y, "o-", color=color, lw=2, ms=5, label=name)
    b.axvline(0.9, color="0.75", lw=1)
    b.set(xlabel="true |η|", ylabel="reco hits per track", ylim=(0, 6.5), xlim=(0, 2.6))
    b.legend(fontsize=11, loc="upper right")
    b.set_title("Hits per track against |η| (at most 6: one per band)", fontsize=12.5, loc="left")
    b.spines[["top", "right"]].set_visible(False)
    b.grid(True, ls=":", color="0.68")
    b.set_axisbelow(True)
    save(fig, "sensors_counts.png")


def planes(row):
    """one barrel muon, side on (r-z) and down the beam (x-y), on the same scale: each reco hit's offset from the true path
    (its simulated hit) with its ±1σ along that view's sideways direction: z in r-z, across the strip in x-y; nothing along r"""
    m = hit[row]
    h, s, sg = xyz[row][m], R["sim"][row][m].astype(float), sig[row][m]
    rr, ps = np.hypot(h[:, 0], h[:, 1]), sg[:, 2] < 0.1
    tang = np.c_[-s[:, 1], s[:, 0]] / np.hypot(s[:, 0], s[:, 1])[:, None]
    eta_s = f"{R['truth'][row][1]:+.2f}".replace("-", "−")
    views = (("plane_rz.png", h[:, 2] - s[:, 2], sg[:, 2], "z − true path [cm]",
              f"Side view (r-z): a {1 / abs(R['truth'][row][0]):.0f} GeV barrel muon, η = {eta_s}"),
             ("plane_xy.png", ((h - s)[:, :2] * tang).sum(1), sg[:, 1], "sideways in x-y (across the strip) − true path [cm]",
              f"Down the beam (x-y): same muon (η = {eta_s}), same scale"))
    for name, off, err, xlabel, title in views:
        plt.rcParams.update({"font.size": 12})
        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        ax.axvline(0, color="0.6", lw=1.5, zorder=0, label="true path (simulated hits)")
        for k, color, lab in ((ps, PS, "pixel-strip (PS) hit, ±1σ"), (~ps, S2, "strip-strip (2S) hit, ±1σ")):
            ax.errorbar(off[k], rr[k], xerr=err[k], fmt="o", color=color, ms=6, capsize=5, lw=2, label=lab)
        for k in (np.flatnonzero(ps)[-1], np.flatnonzero(~ps)[-1]):
            e = 1e4 * err[k]
            label = f"±{e:.0f} µm" if e < 100 else f"±{e / 1e3:.2f} mm" if e < 1e4 else f"±{e / 1e4:.2f} cm"
            ax.text(off[k] + 0.15, rr[k] + 4.5, label, color=PS if ps[k] else S2, ha="left", va="center", fontsize=11.5)
        ax.set(xlim=(-4, 4), ylim=(0, 125), xlabel=xlabel, ylabel="r [cm]")
        ax.set_title(title, fontsize=12.5, loc="left")
        ax.legend(loc="lower left", fontsize=10, framealpha=0.95)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, ls=":", color="0.75")
        ax.set_axisbelow(True)
        if name == "plane_xy.png":  # the x-y bars are too small to see: zoom on one strip hit
            k = np.flatnonzero(~ps)[1]
            ins = ax.inset_axes([0.06, 0.5, 0.36, 0.26])
            ins.axvline(0, color="0.6", lw=1.5)
            ins.errorbar(1e4 * off[k], 0, xerr=1e4 * err[k], fmt="o", color=S2, ms=6, capsize=5, lw=2)
            ins.set(xlim=(-80, 80), ylim=(-1, 1), yticks=[], xlabel="µm")
            ins.set_title(f"zoom: r = {rr[k]:.0f} cm hit, ±80 µm", fontsize=10)
            ins.tick_params(labelsize=9)
            ax.annotate("", (off[k], rr[k]), (0.42, 0.63), xycoords="data", textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8))
            fig.text(0.02, 0.01, "Barrel hits. On the disks the roles swap: z is exact and the radius is coarse.", fontsize=10,
                     color="0.35")
        fig.subplots_adjust(left=0.13, right=0.97, bottom=0.15, top=0.92)  # the same plot area in both pictures
        save(fig, name)


def main():
    cells(), where(), counts()
    test = np.zeros(len(ok), bool)
    test[np.flatnonzero(ok)[np.load(HERE.parent / "hits-signal" / "data" / "split.npz")["test"]]] = True
    ex = np.flatnonzero(ok)[np.load(HERE.parent / "hits-signal" / "data" / "split.npz")["test"][87]]  # the 73 GeV muon of the videos
    assert round(1 / abs(R["truth"][ex][0])) == 73 and not disk[ex].any(), ex
    planes(ex)
    out = dict(cells_cm=CELL, tracks=int(ok.sum()), test_tracks=int(test.sum()))
    for tag, rows in (("all", ok), ("test", test)):
        out[tag] = {name: int((m & rows[:, None]).sum()) for name, m in (("hits", hit), ("ps", is_ps), ("2s", is_2s),
                    ("ps_barrel", is_ps & ~disk), ("ps_disk", is_ps & disk), ("2s_barrel", is_2s & ~disk), ("2s_disk", is_2s & disk))}
    (PLOTS / "sensors.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
