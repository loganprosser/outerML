"""Reco hits vs the best sim-hit (truth-hit) results, per pT group and true |eta| bin, on the same muon-gun test tracks.
  sim hits : the deck's chosen FPGA nets (hits-deck/make_plots.py): d0 16x16 and z0 8x8 on FastFit + inner-hit fits, phi and eta 8x8 on
             the same, pT 8x8 on FastFit + hit offsets; fixed point, 3-seed mean prediction; d0, phi, pT, eta on the displaced test tracks,
             z0 on the prompt ones (as the deck)
  reco hits: the pipeline's robust fit (stage 4) on the track's own stubs, and FastFit on the lower clusters; prompt test tracks (a fit's
             error does not depend on the true d0)
Both as the 1σ resolution (half the 15.87-84.13% interval) per bin of 0.2 in true |eta| with >= 20 tracks. The deck's per-bin plots show the
sample SD of the residuals instead, which the tails make larger.
Two steps:
  lnx4555, from claude_autorun/outerML/hls4ml/reco/reco-pipeline:  PYTHONPATH=../../../small-NN ../../../../venv/bin/python vs_sim.py export
      -> out/vs_sim_reco.npz (reco errors on the test tracks, in the order of the sim-hit test files); copy it to numbers/
  Mac, from hls4ml/reco/reco-pipeline (torch venv for fpga-config/train.py):
      MPLCONFIGDIR=/private/tmp/mplconfig ../../../../SimToRecoDL/venv/bin/python vs_sim.py
      -> plots/vs_sim_<param>.png, numbers/vs_sim.json, numbers/vs_sim_table.tex
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECO = (("stubs_rob", "reco: robust fit, own stubs"), ("both_rob", "reco: robust fit, both sensors"), ("lower_ff", "reco: FastFit"))
UNIT = dict(d0=(r"$d_0$", r"$\mu$m"), z0=(r"$z_0$", r"$\mu$m"), phi=(r"$\phi$", "mrad"), pt=(r"$p_T$", r"% ($p_T^{pred}/p_T^{true}-1$)"),
            eta=(r"$\eta$", r"$10^{-4}$"))
SIM_NET = dict(d0="16×16", z0="8×8", phi="8×8", pt="8×8", eta="8×8")
sig3 = lambda v: f"{v:.{max(0, 2 - int(np.floor(np.log10(abs(v)))))}f}"  # 3 significant digits, no exponent


def export():
    import config as CFG
    import evaluate as EV
    T, F = np.load(CFG.OUT / "tracks_muongun.npz"), np.load(CFG.OUT / "fits_muongun.npz")
    fittable = np.flatnonzero((T["lower"] >= 0).sum(1) >= 3)
    idx = fittable[np.load(CFG.HERE.parents[1] / "hits-signal" / "data" / "split.npz")["test"]]  # the order of fpga-config/data/test_*.npz
    out = dict(pt=T["pt"][idx], eta=T["truth"][idx, 1], c=T["truth"][idx, 0])
    for k, _ in RECO:
        out |= {f"{k}|{t}": e for t, e in EV.errors(F[k][idx], T["truth"][idx]).items()}
    np.savez_compressed(CFG.OUT / "vs_sim_reco.npz", **out)
    print("wrote", CFG.OUT / "vs_sim_reco.npz", len(idx), "tracks")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sim_errors(MP):
    """errors of the deck's chosen sim-hit nets, in the units of evaluate.errors (pT: pT_pred / pT_true - 1 in %)"""
    fct = MP.module("fc_train", MP.FC / "train.py")
    d, p = (dict(np.load(MP.FC / "data" / f"test_{tag}.npz")) for tag in ("disp", "prompt"))
    pred = lambda size, t, s, tag: np.mean([r[1][f"{tag}_fixq_pred_um"] for r in
                                            MP.runs(lambda lr, sd: MP.FC / "runs" / size / f"{t}_{s}_lr{lr}_seed{sd}")], 0)

    def other(t, size, s):  # make_plots.part4 err(): FastFit + the net's correction
        y, c = fct.target(d, t), pred(size, t, s, "disp")
        return 100 * ((1 + y / 100) / (1 + c / 100) - 1) if t == "pt" else (c - y) * (1e-3 if t == "phi" else 1.0)

    E = dict(d0=pred("16x16", "d0", "ff_cl", "disp") - 1e4 * d["d0"], z0=1e4 * p["X"][:, 4] + pred("8x8", "z0", "ff_cl", "prompt") - 1e4 * p["z0"],
             phi=other("phi", "8x8", "ff_cl"), pt=other("pt", "8x8", "ff_local"), eta=other("eta", "8x8", "ff_cl"))
    return E, d


def by_bin(MP, e, pt, aeta):
    out = []
    for g, (lo, hi) in enumerate(zip(MP.PT_EDGES[:-1], MP.PT_EDGES[1:])):
        for a, b in zip(MP.ETA_EDGES[:-1], MP.ETA_EDGES[1:]):
            m = (pt >= lo) & (pt < hi) & (aeta >= a) & (aeta < b)
            if m.sum() >= MP.MIN_TRACKS:
                out.append(dict(group=g, eta=float((a + b) / 2), n=int(m.sum()), res=MP.s68(e[m])))
    return out


def summary(MP, e, pt, aeta):
    out = dict(all=MP.s68(e), barrel=MP.s68(e[aeta < 0.9]))
    for lo, hi in zip(MP.PT_EDGES[:-1], MP.PT_EDGES[1:]):
        out[f"pT {lo:g}-{hi:g}"] = MP.s68(e[(pt >= lo) & (pt < hi)])
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MP = load("deck_plots", HERE.parents[1] / "hits-deck" / "make_plots.py")
    S, d = sim_errors(MP)
    R = dict(np.load(HERE / "numbers" / "vs_sim_reco.npz"))
    assert np.allclose(R["pt"], d["pt"], rtol=1e-5) and np.allclose(R["eta"], d["eta_t"], atol=1e-5) and np.allclose(R["c"], d["c_t"], rtol=1e-5), \
        "reco and sim-hit test tracks differ"
    ok = np.all([np.isfinite(v) for k, v in R.items() if "|" in k], 0)  # the tracks every reco fit reaches (>= 3 own stubs): same tracks both sides
    S, R = {t: e[ok] for t, e in S.items()}, {k: v[ok] for k, v in R.items()}
    print(f"{ok.sum():,} of {len(ok):,} test tracks")
    pt, aeta = d["pt"][ok], np.abs(d["eta_t"][ok])
    J = {t: dict(sim=summary(MP, S[t], pt, aeta), **{k: summary(MP, R[f"{k}|{t}"], pt, aeta) for k, _ in RECO}) for t in UNIT}
    (HERE / "numbers" / "vs_sim.json").write_text(json.dumps(dict(tracks=len(pt), **J), indent=1))
    for t, (sym, unit) in UNIT.items():
        k = 1e-3 if t == "z0" else 1
        sim, reco = by_bin(MP, S[t], pt, aeta), by_bin(MP, R[f"stubs_rob|{t}"], pt, aeta)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
        un = "mm" if t == "z0" else unit.split(" ")[0]
        for a, rows, title in ((ax[0], sim, f"sim hits, best FPGA net ({SIM_NET[t]}): all {sig3(J[t]['sim']['all'] * k)} {un}"),
                               (ax[1], reco, f"reco hits, robust fit on own stubs: all {sig3(J[t]['stubs_rob']['all'] * k)} {un}")):
            for g, (lo, hi) in enumerate(zip(MP.PT_EDGES[:-1], MP.PT_EDGES[1:])):
                sub = [r for r in rows if r["group"] == g]
                lab = rf"$p_T\geq{lo:g}$ GeV" if np.isinf(hi) else rf"$p_T$ {lo:g}–{hi:g} GeV"
                a.plot([r["eta"] for r in sub], [r["res"] * k for r in sub], MP.MARKERS[g] + "-", color=MP.COLORS[g], ms=5, lw=1.6,
                       label=f"{lab} · N={sum(r['n'] for r in sub):,}")
            a.set(yscale="log", title=title)
            a.set_ylabel(f"{sym} 1σ resolution [{un}]")
        lim = [min(a.get_ylim()[0] for a in ax[:2]), max(a.get_ylim()[1] for a in ax[:2])]
        for a in ax[:2]:
            a.set_ylim(*lim)
        s_of = {(r["group"], r["eta"]): r["res"] for r in sim}
        for g in range(len(MP.PT_EDGES) - 1):
            sub = [r for r in reco if r["group"] == g and (g, r["eta"]) in s_of]
            ax[2].plot([r["eta"] for r in sub], [r["res"] / s_of[(g, r["eta"])] for r in sub], MP.MARKERS[g] + "-", color=MP.COLORS[g], ms=5, lw=1.6)
        ax[2].axhline(1, color="0.5", lw=0.8, ls="--")
        ax[2].set(yscale="log", ylabel=f"reco / sim-hit 1σ resolution", title="ratio: reco hits / sim hits (same bin)")
        for a in ax:
            a.set(xlim=(0, 2.9), xlabel=r"true $|\eta|$")
            a.grid(True, which="both", linestyle=":", color="0.8")
            a.spines[["top", "right"]].set_visible(False)
        ax[0].legend(frameon=True, facecolor="white", edgecolor="0.88", fontsize=9, loc="upper left")
        fig.savefig(HERE / "plots" / f"vs_sim_{t}.png", dpi=170)
        plt.close(fig)
    # table rows of summary.tex: per parameter, sim best / reco stubs / ratio; all, barrel, pT groups
    cols = ["all", "barrel"] + [f"pT {lo:g}-{hi:g}" for lo, hi in zip(MP.PT_EDGES[:-1], MP.PT_EDGES[1:])]
    lines = []
    for t, label in (("d0", r"$d_0$ [$\mu$m]"), ("z0", r"$z_0$ [$\mu$m]"), ("phi", r"$\phi$ [mrad]"), ("pt", r"$p_T$ [\%]"), ("eta", r"$\eta$ [$10^{-4}$]")):
        lines.append(f"{label} & sim hits, best net & " + " & ".join(sig3(J[t]["sim"][c]) for c in cols) + r"\\")
        lines.append(f" & reco hits, robust fit on stubs & " + " & ".join(sig3(J[t]["stubs_rob"][c]) for c in cols) + r"\\")
        lines.append(r" & \emph{reco / sim} & " + " & ".join(f"\\emph{{{J[t]['stubs_rob'][c] / J[t]['sim'][c]:.1f}}}" for c in cols) + r"\\")
        lines.append(r"\addlinespace[2pt]")
    (HERE / "numbers" / "vs_sim_table.tex").write_text("\n".join(lines[:-1]) + "\n")
    for t in UNIT:
        print(t, " | ".join(f"{c}: sim {J[t]['sim'][c]:.4g} reco {J[t]['stubs_rob'][c]:.4g} ({J[t]['stubs_rob'][c] / J[t]['sim'][c]:.2f}x)" for c in cols))


if __name__ == "__main__":
    export() if "export" in sys.argv else main()
