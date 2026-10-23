"""Tables and plots for the hits-signal study from runs/*.npz (train.py). Per (regime, inputs) the learning rate with the
best mean holdout NLL over the 3 seeds is used; numbers are 3-seed means +- sd. Paired bootstrap (tracks resampled, the
3-seed mean prediction) for 'with hits minus without'.
Writes tables/*.tex, tables/results.json, plots/*.{pdf,png}.

Run from outerML:
  MPLCONFIGDIR=/private/tmp/mplconfig ../SimToRecoDL/venv/bin/python hls4ml/hits-signal/analysis.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
(HERE / "tables").mkdir(exist_ok=True), (HERE / "plots").mkdir(exist_ok=True)
SETS = ("ff", "ff_raw", "ff_local", "ff_raw_local", "raw")
NICE = {"ff": "FastFit only (5)", "ff_raw": "FastFit + raw hits (35)", "ff_local": "FastFit + local hits (29)",
        "ff_raw_local": "FastFit + raw + local (59)", "raw": "raw hits only (30)"}
COL = {"ff": "0.25", "ff_raw": "#E69F00", "ff_local": "#0072B2", "ff_raw_local": "#009E73", "raw": "#CC79A7"}
LRS, SEEDS = ("0.003", "0.001", "0.0003"), (42, 1337, 2024)
PT_EDGES = (0, 30, 65, 100, 135, np.inf)
ETA_EDGES = np.round(np.arange(0, 2.61, 0.2), 2)
s68 = lambda e: np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2
rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
slope = lambda p, t: float(np.cov(p, t)[0, 1] / np.var(t, ddof=1))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def test(tag):
    d = np.load(HERE / "data" / f"test_{tag}.npz")
    return dict(true=1e4 * d["y"], ff=1e4 * d["X"][:, 3], eta=d["eta"], pt=d["pt"])


def metrics(p, T):
    e, b = p - T["true"], T["eta"] < 0.9
    return dict(core=s68(e), core_barrel=s68(e[b]), core_endcap=s68(e[~b]), rmse=rmse(e), rmse_barrel=rmse(e[b]),
                r=float(np.corrcoef(p, T["true"])[0, 1]), slope=slope(p, T["true"]), bias=float(np.median(e)))


def main():
    Tt = {k: test(k) for k in ("prompt", "disp")}
    R, pick = {}, {}
    for regime in ("disp", "prompt"):
        for s in SETS:
            hold = {lr: [json.loads((HERE / "runs" / f"{regime}_{s}_lr{lr}_seed{sd}.json").read_text())["best_hold_nll"] for sd in SEEDS]
                    for lr in LRS}
            lr = min(hold, key=lambda k: np.mean(hold[k]))
            runs = [np.load(HERE / "runs" / f"{regime}_{s}_lr{lr}_seed{sd}.npz") for sd in SEEDS]
            m = {tag: [metrics(r[f"{tag}_pred_um"], Tt[tag]) for r in runs] for tag in ("prompt", "disp")}
            R[(regime, s)] = dict(lr=lr, hold={k: float(np.mean(v)) for k, v in hold.items()},
                                  mean={tag: {q: float(np.mean([x[q] for x in m[tag]])) for q in m[tag][0]} for tag in m},
                                  sd={tag: {q: float(np.std([x[q] for x in m[tag]])) for q in m[tag][0]} for tag in m},
                                  pred={tag: np.mean([r[f"{tag}_pred_um"] for r in runs], 0) for tag in m},
                                  curves=[r["curve"] for r in runs])
            print(regime, s, "lr", lr, {tag: {q: round(v, 3) for q, v in R[(regime, s)]["mean"][tag].items()} for tag in m})
    ref = {tag: dict(fastfit=metrics(Tt[tag]["ff"], Tt[tag]), zero=metrics(np.zeros_like(Tt[tag]["true"]), Tt[tag])) for tag in Tt}

    # paired bootstrap: (with hits) - (FastFit only), 3-seed mean predictions, same tracks resampled
    rng = np.random.default_rng(0)
    boot = {}
    for regime, q in (("disp", "core"), ("disp", "core_barrel"), ("prompt", "rmse"), ("prompt", "rmse_barrel")):
        T = Tt[regime]
        idx = rng.integers(0, len(T["true"]), (1000, len(T["true"])))
        b = T["eta"] < 0.9
        f = (lambda e, i: s68(e[i])) if q.startswith("core") else (lambda e, i: rmse(e[i]))
        for s in SETS[1:]:
            e0, e1 = R[(regime, "ff")]["pred"][regime] - T["true"], R[(regime, s)]["pred"][regime] - T["true"]
            sel = [i[b[i]] if q.endswith("barrel") else i for i in idx]
            d = np.array([f(e1, i) - f(e0, i) for i in sel])
            full = np.flatnonzero(b) if q.endswith("barrel") else np.arange(len(e0))
            boot[(regime, q, s)] = (f(e1, full) - f(e0, full), *np.percentile(d, [2.5, 97.5]))

    # table: main results
    lines = []
    for regime in ("disp", "prompt"):
        for s in SETS:
            r = R[(regime, s)]
            M, S = r["mean"][regime], r["sd"][regime]
            P = r["mean"]["prompt"]
            if regime == "disp":
                cells = [f"{M['core']:.2f}$\\pm${S['core']:.2f}", f"{M['core_barrel']:.2f}$\\pm${S['core_barrel']:.2f}",
                         f"{M['core_endcap']:.1f}", f"{M['slope']:.3f}", f"{P['slope']:.2f}"]
            else:
                cells = [f"{M['rmse']:.3f}$\\pm${S['rmse']:.3f}", f"{M['rmse_barrel']:.3f}$\\pm${S['rmse_barrel']:.3f}",
                         f"{M['core']:.2f}", f"{M['r']:.3f}", f"{M['slope']:.2f}"]
            lines.append(f"{NICE[s]} & {r['lr']} & " + " & ".join(cells) + r" \\")
        F, Z = ref[regime]["fastfit"], ref[regime]["zero"]
        if regime == "disp":
            lines.append(f"FastFit itself & -- & {F['core']:.2f} & {F['core_barrel']:.2f} & {F['core_endcap']:.1f} & {F['slope']:.3f} & {ref['prompt']['fastfit']['slope']:.2f} \\\\")
        else:
            lines.append(f"FastFit itself & -- & {F['rmse']:.1f} & {F['rmse_barrel']:.1f} & {F['core']:.1f} & {F['r']:.3f} & {F['slope']:.2f} \\\\")
            lines.append(f"predict $d_0=0$ & -- & {Z['rmse']:.3f} & {Z['rmse_barrel']:.3f} & {Z['core']:.2f} & -- & 0 \\\\")
        (HERE / "tables" / f"main_{regime}.tex").write_text("\n".join(lines) + "\n")
        lines = []

    # table: bootstrap deltas
    lines = []
    for s in SETS[1:]:
        cells = []
        for key in (("disp", "core"), ("disp", "core_barrel"), ("prompt", "rmse"), ("prompt", "rmse_barrel")):
            d, lo, hi = boot[key + (s,)]
            cells.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" if key[0] == "disp" else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"{NICE[s]} & " + " & ".join(cells) + r" \\")
    (HERE / "tables" / "delta.tex").write_text("\n".join(lines) + "\n")

    # table: displaced regime, barrel core by true pT
    T = Tt["disp"]
    lines = []
    for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        s = (T["eta"] < 0.9) & (T["pt"] >= lo) & (T["pt"] < hi)
        cells = [f"{s68(T['ff'][s] - T['true'][s]):.1f}"] + [f"{s68(R[('disp', k)]['pred']['disp'][s] - T['true'][s]):.1f}" for k in SETS]
        lines.append((f"$\\geq${lo}" if np.isinf(hi) else f"{lo}--{hi}") + f" & {int(s.sum()):,} & " + " & ".join(cells) + r" \\")
    (HERE / "tables" / "by_pt.tex").write_text("\n".join(lines) + "\n")

    # table: lr scan (mean holdout NLL), shows every set got the same tuning
    lines = [f"{reg} & {NICE[s]} & " + " & ".join(f"{R[(reg, s)]['hold'][lr]:.4f}" for lr in LRS) + r" \\" for reg in ("disp", "prompt") for s in SETS]
    (HERE / "tables" / "lr.tex").write_text("\n".join(lines) + "\n")

    (HERE / "tables" / "results.json").write_text(json.dumps(dict(
        results={f"{k[0]}|{k[1]}": {q: v for q, v in r.items() if q not in ("pred", "curves")} for k, r in R.items()},
        ref=ref, boot={"|".join(k): v for k, v in boot.items()}), indent=1, default=float))

    # plot 1: core width vs |eta| (displaced regime) and RMSE vs |eta| (prompt regime)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    mid = (ETA_EDGES[:-1] + ETA_EDGES[1:]) / 2
    for a, regime, stat, ylab in ((ax[0], "disp", s68, r"core width of $d_0$ error [$\mu$m]"), (ax[1], "prompt", rmse, r"$d_0$ RMSE [$\mu$m]")):
        T = Tt[regime]
        bins = [(T["eta"] >= lo) & (T["eta"] < hi) for lo, hi in zip(ETA_EDGES[:-1], ETA_EDGES[1:])]
        curves = [("FastFit", T["ff"], "o--", "0.6")] + [(NICE[s], R[(regime, s)]["pred"][regime], "s-", COL[s]) for s in SETS]
        if regime == "prompt":
            curves.append(("predict 0", np.zeros_like(T["true"]), "k:", "k"))
        for lab, p, fmt, c in curves:
            a.plot(mid, [stat(p[m] - T["true"][m]) for m in bins], fmt, color=c, ms=3, lw=1.2, label=lab)
        a.set_yscale("log")
        a.set_xlabel(r"true $|\eta|$")
        a.set_ylabel(ylab)
        a.grid(True, which="both", ls=":", color="0.85")
    ax[0].set_title(r"trained and tested on flat $\pm$2 mm $d_0$ (measuring)", fontsize=9)
    ax[1].set_title(r"trained and tested on real prompt tracks", fontsize=9)
    ax[0].legend(fontsize=6.5, frameon=False)
    fig.savefig(HERE / "plots" / "vs_eta.pdf")
    fig.savefig(HERE / "plots" / "vs_eta.png", dpi=170)
    plt.close(fig)

    # plot 2: holdout NLL vs step for the chosen lr (median of the 3 seeds, 5-point running median); dot = best checkpoint
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    for a, regime, ylim in ((ax[0], "disp", (-2.95, -2.55)), (ax[1], "prompt", (0.40, 0.56))):
        for s in SETS:
            c = np.median(np.stack([cv[:, 2] for cv in R[(regime, s)]["curves"]]), 0)
            sm = np.array([np.median(c[max(0, i - 2):i + 3]) for i in range(len(c))])
            st = R[(regime, s)]["curves"][0][:, 0]
            a.plot(st, sm, color=COL[s], lw=1.3, label=NICE[s])
            a.plot(st[np.argmin(sm)], sm.min(), "o", color=COL[s], ms=4)
        a.set_ylim(*ylim)
        a.set_xscale("log")
        a.set_xlabel("optimizer step (batch 512)")
        a.set_ylabel("holdout NLL (lower is better)")
        a.set_title({"disp": "flat-prior regime (1.4M training rows)", "prompt": "prompt regime (87k training rows)"}[regime], fontsize=9)
        a.grid(True, which="both", ls=":", color="0.85")
    ax[0].legend(fontsize=6.5, frameon=False)
    fig.savefig(HERE / "plots" / "curves.pdf")
    fig.savefig(HERE / "plots" / "curves.png", dpi=170)
    plt.close(fig)

    # plot 3: codex-style predicted vs true, barrel, prompt regime and displaced regime (zoom), FastFit only vs best hits set
    best = "ff_local"
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 7.2), layout="constrained")
    for i, (regime, lim) in enumerate((("prompt", 40), ("disp", 300))):
        T = Tt[regime]
        b = (T["eta"] < 0.9) & ((np.abs(T["true"]) < lim) if regime == "disp" else True)
        for a, (lab, p, c) in zip(ax[i], (("FastFit", T["ff"], "0.5"), (NICE["ff"], R[(regime, "ff")]["pred"][regime], "tab:red"),
                                           (NICE[best], R[(regime, best)]["pred"][regime], "tab:blue"))):
            t, q = T["true"][b], p[b]
            a.scatter(t, np.clip(q, -1.6 * lim, 1.6 * lim), s=3, alpha=0.2, lw=0, color=c, rasterized=True)
            a.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
            a.set_xlim(-lim, lim), a.set_ylim(-1.6 * lim, 1.6 * lim)
            a.set_title(f"{lab}\n{'prompt' if regime == 'prompt' else 'flat-prior'} regime, barrel: r {np.corrcoef(q, t)[0, 1]:.3f}, "
                        f"slope {slope(q, t):.2f}, core {s68(q - t):.1f} µm", fontsize=7.5)
            a.set_xlabel(r"true $d_0$ [$\mu$m]")
            a.set_ylabel(r"predicted $d_0$ [$\mu$m]")
            a.grid(alpha=0.2)
    fig.savefig(HERE / "plots" / "scatter.pdf", dpi=200)
    fig.savefig(HERE / "plots" / "scatter.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
