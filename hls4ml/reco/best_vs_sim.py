"""Best reco-hit result vs best sim-hit result, same muon-gun test tracks (12,126 per set), 1-sigma resolution (half the 15.87-84.13% interval).
  sim hits : the deck's chosen FPGA nets (hits-deck/make_plots.py): d0 16x16, z0 8x8, phi 8x8, eta 8x8 (FastFit + inner hits), pT 8x8 (FastFit +
             hit offsets); fixed point, 3-seed mean prediction, lr with the best holdout NLL (make_plots.runs). Trained on displaced tracks;
             evaluated on both test sets (disp = +-2 mm copies, prompt = the original tracks).
  reco hits: reco-improve's per-track fits (fits_test_{disp,prompt}.npz) with the lookup table (LUT: median error per charge, |eta| bin, |c| octile
             of 200k muon training rows, subtracted) and, on the prompt set only, the beam-line variants gated by chi2 ("beam if it fits").
             "best" per parameter and set = the lowest all-track 1-sigma among the candidates CANDIDATES[set] (chosen on the test tracks themselves).
Steps:
  lnx4555, from claude_autorun/outerML/hls4ml/reco:  PYTHONPATH=../../small-NN ../../../venv/bin/python best_vs_sim.py export
      -> best_vs_sim_reco.npz (per-track reco errors of every variant + truth, in the order of fpga-config/data*/test_*.npz); asserts that
         the errors reproduce reco-improve/results.json; copy the npz here (a few MB)
  Mac, from hls4ml/reco (torch venv for fpga-config/train.py; the sim-hit runs are only complete on the Mac):
      MPLCONFIGDIR=/private/tmp/mplconfig ../../../SimToRecoDL/venv/bin/python best_vs_sim.py
      -> best_vs_sim.json, best_vs_sim_{disp,prompt}.tex (LaTeX table rows, one file per set), best_vs_sim.png ('plot' redraws it alone)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FC = HERE.parent / "fpga-config"
T5 = ("d0", "z0", "phi", "pt", "eta")
SETS = dict(disp="test_disp", prompt="test_prompt")
NOBEAM = ("FastFit", "W2 first", "R2 first", "W2 chosen", "R2 chosen", "FPGA first", "FPGA chosen")
NOBEAM = NOBEAM + tuple(v + " + LUT" for v in ("R2 first", "R2 chosen", "FPGA first", "FPGA chosen"))  # evaluate.LUT_BASES
BEAM = ("R2 chosen, beam if it fits", "R2 chosen, beam if it fits + LUT")
CANDIDATES = dict(disp=NOBEAM, prompt=NOBEAM + BEAM)  # no "oracle" variants (they pick the cluster nearest the simhit: truth); not "R2 chosen + beam" (always on): reco-improve rejects it, it ruins displaced tracks
sig3 = lambda v: f"{v:.{max(0, 2 - int(np.floor(np.log10(abs(v)))))}f}"


def export():
    sys.path.insert(0, str(HERE / "reco-improve"))
    import evaluate as EV  # on the cluster; imports fpga-config/train.py
    rng = np.random.default_rng(0)
    f = {k: EV.load(k) for k in ("test_prompt", "test_disp", "train")}
    dd = {k: dict(np.load(FC / "data_reco" / f"{k}.npz")) for k in ("test_prompt", "test_disp")}
    tr = dict(np.load(FC / "data_reco" / "train_disp.npz"))
    n_tr = len(tr["d0"])
    tr = {k: v[f["train"]["rows"]] for k, v in tr.items()}
    mirrored = (f["train"]["rows"] // (n_tr // EV.T.K_COPIES)) % 2 == 1
    E_tr = EV.mu_errors(f["train"], tr)
    ref = json.loads((HERE / "reco-improve" / "results.json").read_text())["mu"]
    out = {}
    for k in ("test_prompt", "test_disp"):
        d, g = dd[k], f[k]
        assert np.array_equal(g["rows"], np.arange(len(d["pt"]))), "reco-improve rows are not the test rows in order"
        E = EV.mu_errors(g, d)
        EV.add_luts(E, g, E_tr, f["train"], mirrored)
        reg = EV.regions(d["eta"], d["pt"])
        worst = 0.0
        for v, e in E.items():
            for t in T5:
                out[f"{k}|{v}|{t}"] = e[t].astype(np.float32)
                worst = max(worst, abs(EV.scores(e[t], reg)["all"] / ref[k][v][t]["all"] - 1))
        print(f"{k}: all variants/targets vs results.json, max relative difference {worst:.2e}")
        assert worst < 1e-6
        out |= {f"{k}|truth|{c}": d[c] for c in ("pt", "eta", "c_t", "d0", "z0", "phi_t")}
    np.savez_compressed(HERE / "best_vs_sim_reco.npz", **out)
    print("wrote", HERE / "best_vs_sim_reco.npz")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sim_errors(MP, fct, d, tag):
    """errors of the deck's chosen nets on test set d (tag disp or prompt), units of reco-improve/evaluate (pT: pT_pred/pT_true - 1 in %)"""
    pred = lambda size, t, s: np.mean([r[1][f"{tag}_fixq_pred_um"] for r in
                                       MP.runs(lambda lr, sd: MP.FC / "runs" / size / f"{t}_{s}_lr{lr}_seed{sd}")], 0)

    def other(t, s):  # make_plots.part4 err(): FastFit + the net's correction
        y, c = fct.target(d, t), pred("8x8", t, s)
        return 100 * ((1 + y / 100) / (1 + c / 100) - 1) if t == "pt" else (c - y) * (1e-3 if t == "phi" else 1.0)

    return dict(d0=pred("16x16", "d0", "ff_cl") - 1e4 * d["d0"], z0=1e4 * d["X"][:, 4] + pred("8x8", "z0", "ff_cl") - 1e4 * d["z0"],
                phi=other("phi", "ff_cl"), pt=other("pt", "ff_local"), eta=other("eta", "ff_cl"))


def regions(MP, pt, aeta):
    g = {"all": np.ones(len(pt), bool), "barrel": aeta < 0.9}
    g |= {f"pT {lo:g}-{hi:g}": (pt >= lo) & (pt < hi) for lo, hi in zip(MP.PT_EDGES[:-1], MP.PT_EDGES[1:])}
    return g


def bins(MP, es, er, pt, aeta):
    """reco/sim ratio of the 1-sigma resolution per (pT group, 0.2 |eta| bin) with >= MIN_TRACKS tracks"""
    rows = []
    for g, (lo, hi) in enumerate(zip(MP.PT_EDGES[:-1], MP.PT_EDGES[1:])):
        for a, b in zip(MP.ETA_EDGES[:-1], MP.ETA_EDGES[1:]):
            m = (pt >= lo) & (pt < hi) & (aeta >= a) & (aeta < b)
            if m.sum() >= MP.MIN_TRACKS:
                rows.append(dict(pT=f"{lo:g}-{hi:g}", eta=f"{a:g}-{b:g}", n=int(m.sum()), sim=MP.s68(es[m]), reco=MP.s68(er[m]), ratio=MP.s68(er[m]) / MP.s68(es[m])))
    return rows


def main():
    MP = load("deck_plots", HERE.parent / "hits-deck" / "make_plots.py")
    VS = load("vs_sim", HERE / "reco-pipeline" / "vs_sim.py")
    fct = MP.module("fc_train", MP.FC / "train.py")
    R = np.load(HERE / "best_vs_sim_reco.npz")
    ref = json.loads((HERE / "reco-improve" / "results.json").read_text())["mu"]
    J, cols, tex = dict(), None, {}
    for s, k in SETS.items():
        d = dict(np.load(FC / "data" / f"{k}.npz"))
        # alignment: the reco rows are the sim test rows, track by track (same pT, |eta|, true curvature, d0, z0); phi_t differs by design: the
        # canonical frame puts the innermost hit at phi = 0, and that hit is a reco hit on one side and a sim hit on the other
        al = {c: float(np.abs(R[f"{k}|truth|{c}"] - d[c]).max()) for c in ("pt", "eta", "c_t", "d0", "z0")}
        assert al["pt"] == 0 and al["c_t"] == 0 and al["d0"] < 1e-12 and al["z0"] == 0 and np.allclose(R[f"{k}|truth|eta"], d["eta"]), al
        print(f"alignment {s}: {len(d['pt']):,} tracks, max |reco-file truth - sim-file truth|: {al}; phi_t (frame) 1-sigma diff "
              f"{1e3 * MP.s68(R[f'{k}|truth|phi_t'] - d['phi_t']):.3f} mrad")
        S = sim_errors(MP, fct, d, s)
        if s == "disp":  # the same errors as reco-pipeline/vs_sim.py (displaced for d0, phi, pT, eta; prompt for z0)
            S0 = VS.sim_errors(MP)[0]
            assert all(np.allclose(S[t], S0[t]) for t in ("d0", "phi", "pt", "eta")), "sim-hit errors differ from vs_sim.py"
        pt, aeta = d["pt"], d["eta"]
        reg = regions(MP, pt, aeta)
        cols = list(reg)
        J[s] = dict(tracks=len(pt), alignment=al, counts={c: int(m.sum()) for c, m in reg.items()}, param={})
        for t in T5:
            cand = {v: R[f"{k}|{v}|{t}"].astype(np.float64) for v in CANDIDATES[s]}
            allv = {v: MP.s68(e[np.isfinite(e)]) for v, e in cand.items()}
            best = min(allv, key=allv.get)
            er, es = cand[best], S[t]
            ok = np.isfinite(er)
            assert ok.all(), (s, t, best, (~ok).sum())  # every track is fitted: same tracks on both sides
            summ = lambda e: {c: MP.s68(e[m]) for c, m in reg.items()}
            sm, rm = summ(es), summ(er)
            b = bins(MP, es, er, pt, aeta)
            lo = min(b, key=lambda r: r["ratio"])
            lo100 = min([r for r in b if r["n"] >= 100], key=lambda r: r["ratio"])
            J[s]["param"][t] = dict(best_reco=best, sim=sm, reco=rm, ratio={c: rm[c] / sm[c] for c in cols}, reco_all_by_variant=allv,
                                    reco_improve_value=ref[k][best][t]["all"], smallest_ratio_bin=lo, smallest_ratio_bin_n100=lo100,
                                    by_bin=b)
            print(f"{s:6s} {t:3s} best reco: {best:34s} all sim {sm['all']:.4g} reco {rm['all']:.4g} ({rm['all'] / sm['all']:.2f}x); "
                  f"min ratio {lo['ratio']:.2f} at pT {lo['pT']} |eta| {lo['eta']} (n={lo['n']}); n>=100: {lo100['ratio']:.2f} at pT {lo100['pT']} |eta| {lo100['eta']}")
        tex[s] = [f"% {'displaced (+-2 mm) test tracks, reco without the beam line' if s == 'disp' else 'prompt test tracks, reco with the beam line where reco-improve uses it'}"
                   f" ({len(pt):,} tracks; columns: all, barrel, pT groups {[c[3:] for c in cols[2:]]})"]
        lines = []
        for t, label in (("d0", r"$d_0$ [$\mu$m]"), ("z0", r"$z_0$ [$\mu$m]"), ("phi", r"$\phi$ [mrad]"), ("pt", r"$p_T$ [\%]"), ("eta", r"$\eta$ [$10^{-4}$]")):
            p = J[s]["param"][t]
            lines += [f"{label} & sim hits, best net & " + " & ".join(sig3(p["sim"][c]) for c in cols) + r"\\",
                      " & reco hits, best & " + " & ".join(sig3(p["reco"][c]) for c in cols) + r"\\",
                      r" & \emph{reco / sim} & " + " & ".join(f"\\emph{{{p['ratio'][c]:.1f}}}" for c in cols) + r"\\", r"\addlinespace[2pt]"]
        tex[s] += lines[:-1]
    # reproduction of reco-improve's headline (displaced: R2 chosen + LUT; prompt: gated beam) straight from the exported per-track errors
    rep = {}
    for k, v in (("test_disp", "R2 chosen + LUT"), ("test_prompt", "R2 chosen, beam if it fits + LUT"), ("test_prompt", "R2 chosen + LUT")):
        rep[f"{k}|{v}"] = {t: dict(here=MP.s68(R[f"{k}|{v}|{t}"].astype(np.float64)), results_json=ref[k][v][t]["all"]) for t in T5}
    J["reproduction"] = rep
    (HERE / "best_vs_sim.json").write_text(json.dumps(J, indent=1))
    for s, rows in tex.items():
        (HERE / f"best_vs_sim_{s}.tex").write_text("\n".join(rows) + "\n")
    for key, r in rep.items():
        print("reproduce", key, {t: f"{v['here']:.4g}/{v['results_json']:.4g}" for t, v in r.items()})


def plot():
    """best_vs_sim.png: 1-sigma resolution per pT group, sim-hit nets vs best reco (displaced, no beam line) and reco with the beam line (prompt)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    J = json.loads((HERE / "best_vs_sim.json").read_text())
    groups = [c for c in J["disp"]["counts"] if c.startswith("pT")]
    names = [g[3:].replace("135-inf", "≥135").replace("-", "–") for g in groups]
    from matplotlib.ticker import FormatStrFormatter
    fig, ax = plt.subplots(1, 5, figsize=(17, 4.0), layout="constrained")
    for a, (t, lab) in zip(ax, (("d0", r"$d_0$ [$\mu$m]"), ("z0", r"$z_0$ [mm]"), ("phi", r"$\phi$ [mrad]"), ("pt", r"$p_T$ [%]"), ("eta", r"$\eta$ [$10^{-4}$]"))):
        k = 1e-3 if t == "z0" else 1
        for s, key, col, ls, name in (("disp", "sim", "#0072B2", "-", "sim hits, best net"), ("disp", "reco", "#D55E00", "-", "reco hits, best fit (no beam line)"),
                                      ("prompt", "reco", "#E69F00", "--", "reco hits + beam line (prompt tracks)")):
            if t == "d0" and s == "prompt":
                continue  # the beam line (d0 = 0 +- 10 um) sets prompt d0 to the beam-spot spread
            a.plot(range(len(groups)), [J[s]["param"][t][key][g] * k for g in groups], ls, marker="o", color=col, lw=2, ms=6, label=name)
        a.set(yscale="log", xticks=range(len(groups)), xticklabels=names, xlabel=r"true $p_T$ [GeV]", ylabel=f"1σ resolution, {lab}")
        a.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        a.yaxis.set_minor_formatter(FormatStrFormatter("%g") if t == "pt" else FormatStrFormatter(""))
        a.grid(True, which="both", linestyle=":", color="0.85")
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax[2].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False, fontsize=11)
    fig.savefig(HERE / "best_vs_sim.png", dpi=170)


if __name__ == "__main__":
    export() if "export" in sys.argv else plot() if "plot" in sys.argv else (main(), plot())
