"""manual-gigafitter compare.tex: the L1 Kalman filters we run now against the gigafitter, and both against the best possible (Cramer-Rao limits).
cluster: bash run.sh compare.py [B=400]  -> ../compare.json, ../plots/cmp_{stubs,stubs_barrel,limit,reco}.{pdf,png}, ../cmp_{stubs,wl,ladder,reco}.tex
         bash run.sh compare.py plots    redraws figures and tables from ../compare.json (no bootstrap)
L1 stubs (gun17, no pileup; the muons of results_g17.json): official KF (CMSSW default float KF), firmware KF (bit-accurate emulation; 4 parameters, no d0),
gigafitter = gigafit + Lorentz + LUT, improved KF + LUT (best fit we have); per-muon limits of kf-limit lim_{A,B}.npz, 1 sigma of the Gaussian mixture (ES.mix1s):
  all with the measured stub errors, real scattering, the pre-first-stub kink and the beam line (beam mode):
  L1pm = stub positions, no bend (the gigafitter's inputs; lim_extra.py -> data/lim_extra_{A,B}.npz); L4m = + bend (best any fit can do with the official track's stubs).
  kf-limit's overlap-stub sets X2a/X2b are not used: X2a differs from L4m by up to 6 % per muon even without an overlap stub, and is degenerate (z0 ~0 or ~1000x) for some muons.
Reco hits (manual-gigafitter test tracks, another sample, 5 pT groups): official KF model O5 (kf-reco), plain gigafit, U3 = both sensors + worst-hit removal + LUT, limit with both sensors (upgrade)."""
import json
import sys

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import evaluate_stubs as ES  # noqa: E402

ROOT = ES.HERE.parent
SETS = ("L1pm", "L4m")
G, OFF, OFFL, FW, IMP = "gigafit + Lorentz + LUT", "official KF", "official KF + LUT", "firmware KF", "improved KF + LUT"
PARS = ("pt", "d0", "z0", "phi", "eta")  # d0 from free mode, the rest from beam mode (as the papers)
MODE = dict(pt="beam", d0="free", z0="beam", phi="beam", eta="beam")
UNIT = dict(pt=r"% of $p_T$", d0=r"$\mu$m", z0="mm", phi="mrad", eta=r"$10^{-4}$")
TUNIT = dict(pt=r"\% of $p_T$", d0=r"\textmu m", z0="mm", phi="mrad", eta=r"$10^{-4}$")
TNAME = dict(pt=r"$p_T$", d0=r"$d_0$", z0=r"$z_0$", phi=r"$\phi$", eta=r"$\eta$")
_hol = ES.hol_limit_fw


def hol(c):
    """ES.hol_limit_fw + the per-muon limits of the other information sets, keyed 'SET|par' (same muon order, so prepare maps them with the same index)"""
    D, Efl, Efw, lim = _hol(c)
    for s in SETS:
        a = []
        for n in "AB":
            f = np.load(ES.RECO / "kf-limit" / f"lim_{n}.npz")
            if s == "L1pm":
                x = np.load(ES.DATA / f"lim_extra_{n}.npz")
                assert np.array_equal(x["evt"], f["evt"]) and np.array_equal(x["tp"], f["tp"])
                a.append(x["sig"][:, c, list(x["names"]).index(s)])
            else:
                a.append(f["sig"][:, c, list(f["names"]).index(s)])
        a = np.concatenate(a)
        for p in ES.PAR:
            lim[f"{s}|{p}"] = a[:, ES.COL[p]] * (1.0 if p == "pt" else ES.SIGU[p])
    return D, Efl, Efw, lim


ES.hol_limit_fw = hol


def stubs(nb):
    out = {}
    for mode in ("beam", "free"):
        ctx = ES.prepare("g17", mode)
        D, E, lim, pars = ctx["D"], ctx["E"], ctx["lim"], ctx["pars"]
        for p in pars:
            assert np.array_equal(lim[p], lim[f"L4m|{p}"], equal_nan=True)
        m = ctx["common"].copy()
        for s in SETS:
            for p in pars:
                m &= np.isfinite(lim[f"{s}|{p}"])
        dropped = int(ctx["common"].sum() - m.sum())
        ctx["common"] = m
        rows = [r for r in (OFF, OFFL, FW, G, IMP) if r in E]
        sig, n = {r: {} for r in rows} | {f"limit {s}": {} for s in SETS}, {}
        for p in pars:
            for g in ES.REG:
                for b, bn in enumerate(ES.BINS):
                    cm = m & ES.HR.cell_mask(D, g, b)
                    k = f"{p}|{g}|{bn}"
                    for r in rows:
                        sig[r][k] = float(ES.s68(E[r][p][cm]))
                    for s in SETS:
                        sig[f"limit {s}"][k] = ES.mix1s(lim[f"{s}|{p}"][cm], p)
                    n[k] = int(cm.sum())
        w = ES.wtl(ctx, [G], nb, refs=tuple(r for r in (OFF, OFFL, FW) if r in E))
        out[mode] = dict(n=int(m.sum()), dropped_for_limits=dropped, notes=ctx["notes"], sigma=sig, n_cell=n, wtl={k: v["count"] for k, v in w.items()},
                         wtl_param=ES.per_param(w, pars), cells={k: v["cells"] for k, v in w.items()})
        print(mode, out[mode]["n"], "dropped", dropped, {k: v["count"] for k, v in w.items()}, flush=True)
    pu = json.load(open(ES.HERE / "results_pu.json"))
    k = f"{G} vs {OFF}"
    out["pu200"] = {mode: dict(wtl={k: pu[mode]["wtl"][k]["count"]}, wtl_param={k: pu[mode]["wtl_param"][k]}, n=pu[mode]["notes"]["n_common"]) for mode in ("beam", "free")}
    old = json.load(open(ES.HERE / "results_g17.json"))  # self-check against the follow-up's tables
    out["check_vs_results_g17"] = {mode: dict(wtl_old=old[mode]["wtl"][f"{G} vs {OFF}"]["count"], wtl_new=out[mode]["wtl"][f"{G} vs {OFF}"],
                                              max_rel_sigma_diff=max(abs(out[mode]["sigma"][r][k] / old[mode]["sigma"][r2][k] - 1) for r, r2 in ((G, G), (OFF, OFF), ("limit L4m", "Cramer-Rao limit (L4m)"))
                                                                     for k in out[mode]["sigma"][r] if np.isfinite(old[mode]["sigma"][r2][k]))) for mode in ("beam", "free")}
    return out


def reco():
    K = json.load(open(ROOT / "kf-reco" / "kf_reco.json"))
    U = json.load(open(ROOT / "upgrade" / "results_upgrade.json"))
    f = lambda d: {k: (np.nan if v is None else float(v)) for k, v in d.items()}
    sig = {"O5": f(K["rows"]["O5"]["s68"]), "plain": f(U["rows"]["plain"]["s68"]), "U3": f(U["rows"]["U3"]["s68"]), "limit": f(U["rows"]["limit"]["s68"])}
    kp = f(K["refs"]["plain"]["s68"])
    diff = max(abs(kp[k] / sig["plain"][k] - 1) for k in kp if np.isfinite(kp[k]) and np.isfinite(sig["plain"][k]))
    return dict(bins=K["bins"], sigma=sig, n_tracks=K["n_tracks"], plain_kfreco_vs_upgrade_max_rel_diff=diff,
                dsp=dict(U3=U["dsp"]["U3"], plain=U["dsp"]["plain"]))  # O5 351 DSP (cost.py counting): kf-reco report, revision 2026-12-02 (local kf_reco.json only)


def panel_axes():
    fig, axs = plt.subplots(2, 3, figsize=(6.4, 4.4))
    axs = axs.ravel()
    axs[5].axis("off")
    return fig, axs[:5], axs[5]


def plot(S, series, labels, fname, xl, title=None):
    """series: (key, label, color, style); S(key, par, bin) -> 1 sigma; writes fname and a 200 dpi PNG next to it"""
    fig, axs, lax = panel_axes()
    for ax, p in zip(axs, PARS):
        for key, lab, col, st in series:
            y = [S(key, p, b) for b in range(len(labels))]
            if not np.isfinite(y).any():
                continue
            lw = 1.6 if st.startswith("--") or st.startswith(":") else 1
            ax.plot(range(len(labels)), y, st, color=col, ms=3, lw=lw, label=lab)
        if p in ("d0", "phi"):  # > 1 decade: log with plain-number labels
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(range(len(labels)), labels, fontsize=6, rotation=45)
        ax.set_title(r"1$\sigma$ " + {"pt": r"$p_T$", "d0": r"$d_0$", "z0": r"$z_0$", "phi": r"$\phi$", "eta": r"$\eta$"}[p] + f" [{UNIT[p]}]", fontsize=8)
        ax.grid(alpha=0.25, which="both")
        ax.tick_params(labelsize=6)
        ax.set_xlabel(xl, fontsize=7)
    h, lab = [], []
    for ax in axs:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    lax.legend(h, lab, loc="center", frameon=False, fontsize=6.5)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95) if title else (0, 0, 1, 1))
    fig.savefig(ROOT / "plots" / fname)
    fig.savefig(ROOT / "plots" / fname.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)


def fmt(v):
    """3 significant digits, trailing zeros kept (1.40, 21.0)"""
    return "--" if v is None or not np.isfinite(v) else (f"{v:#.3g}".rstrip(".") if v < 1000 else f"{v:,.0f}")


def write(res):
    st = res["stubs"]
    sG = lambda key, p, b, g: st[MODE[p]]["sigma"].get(key, {}).get(f"{p}|{g}|{ES.BINS[b]}", np.nan)
    sS = lambda key, p, b: sG(key, p, b, "all")
    lab7 = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", "135+"]
    for g, fn, nm in (("all", "cmp_stubs.pdf", r"all $|\eta|$"), ("barrel", "cmp_stubs_barrel.pdf", r"barrel, $|\eta| < 0.9$")):
        nb = [sum(st[m]["n_cell"][f"{p}|{g}|{b}"] for b in ES.BINS) for m, p in (("beam", "pt"), ("free", "d0"))]
        plot(lambda key, p, b: sG(key, p, b, g),
             [(OFF, "official Kalman filter (CMSSW default)", "k", "o-"), (FW, "firmware Kalman filter (bit-accurate, no $d_0$)", "0.55", "x-"),
              (G, "gigafitter (Lorentz shift + LUT)", "#7570b3", "^-"), ("limit L4m", "best possible with the official track's stubs (Cramér-Rao)", "k", "--")],
             lab7, fn, r"true $p_T$ [GeV]", f"Official L1 stubs, {nm}: {nb[0]:,} muons ($d_0$: {nb[1]:,})")
    plot(sS, [(G, "gigafitter (Lorentz shift + LUT)", "#7570b3", "^-"), (IMP, "improved Kalman filter + LUT (best fit we have)", "#d95f02", "s-"),
              ("limit L1pm", "best possible with stub positions only\n(the gigafitter's inputs; Cramér-Rao)", "#7570b3", "--"),
              ("limit L4m", "best possible with positions + bend\n(the official track's stubs; Cramér-Rao)", "k", "--")],
         lab7, "cmp_limit.pdf", r"true $p_T$ [GeV]")
    rc = res["reco"]
    sR = lambda key, p, b: rc["sigma"][key].get(f"{p}|all|{rc['bins'][b]}", np.nan)
    plot(sR, [("O5", "official Kalman filter model (kf-reco O5)", "k", "o-"), ("plain", "gigafitter, plain (one sensor)", "#7570b3", "^-"),
              ("U3", "gigafitter, both sensors + hit removal + LUT", "#e7298a", "D-"), ("limit", "best possible, both sensors of 6 hit slots\n(Cramér-Rao)", "k", "--")],
         ["0-30", "30-65", "65-100", "100-135", "135+"], "cmp_reco.pdf", r"true $p_T$ [GeV]")

    # Table: 1 sigma on the stubs, every pT bin
    L = []
    for p in PARS:
        rows = [(OFF, "official Kalman filter"), (FW, "firmware Kalman filter"), (G, "gigafitter"), ("limit L4m", "best possible (official track's stubs)")]
        L.append(r"\midrule" + "\n" + rf"\multicolumn{{8}}{{l}}{{{TNAME[p]} [{TUNIT[p]}]}} \\")
        for key, nm in rows:
            if key == FW and p == "d0":
                continue
            L.append(f"{nm} & " + " & ".join(fmt(sS(key, p, b)) for b in range(7)) + r" \\")
    (ROOT / "cmp_stubs.tex").write_text("\n".join(L) + "\n")

    # Table: better / tie / worse cells of the gigafitter
    L = []
    for nm, mode_src in ((f"{G} vs {OFF}", "g17"), (f"{G} vs {OFFL}", "g17"), (f"{G} vs {FW}", "g17"), (f"{G} vs {OFF}", "pu")):
        cells, tot = [], np.zeros(3, int)
        for p in PARS:
            src = st[MODE[p]] if mode_src == "g17" else st["pu200"][MODE[p]]
            d = src["wtl_param"].get(nm, {}).get(p)
            if d is None:
                cells.append("--")
                continue
            cells.append(f"{d['W']}/{d['T']}/{d['L']}")
            tot += [d["W"], d["T"], d["L"]]
        ref = nm.split(" vs ")[1].replace("official KF + LUT", "official Kalman filter + LUT").replace("official KF", "official Kalman filter").replace("firmware KF", "firmware Kalman filter")
        L.append(f"{ref}{', 200 pileup' if mode_src == 'pu' else ''} & " + " & ".join(cells) + f" & {tot[0]}/{tot[1]}/{tot[2]} " + r"\\")
    (ROOT / "cmp_wl.tex").write_text("\n".join(L) + "\n")

    # Table: the ladder at 2-5 and >= 135 GeV
    L = []
    rows = [(OFF, "official Kalman filter"), (G, "gigafitter"), (IMP, "improved Kalman filter + LUT"), None,
            ("limit L1pm", "stub positions only (the gigafitter's inputs)"), ("limit L4m", "positions + bend (the official track's stubs)")]
    for r in rows:
        if r is None:
            L.append(r"\midrule" + "\n" + r"\multicolumn{11}{l}{best possible (Cramér--Rao limit) with:} \\")
            continue
        key, nm = r
        L.append(f"{nm} & " + " & ".join(fmt(sS(key, p, b)) for p in PARS for b in (0, 6)) + r" \\")
    (ROOT / "cmp_ladder.tex").write_text("\n".join(L) + "\n")

    # Table: reco hits
    L = []
    for p in PARS:
        L.append(r"\midrule" + "\n" + rf"\multicolumn{{6}}{{l}}{{{TNAME[p]} [{TUNIT[p]}]}} \\")
        for key, nm in (("O5", "official Kalman filter model (O5)"), ("plain", "gigafitter, plain"), ("U3", "gigafitter, both sensors + hit removal + LUT"), ("limit", "best possible (both sensors, 6 hit slots)")):
            L.append(f"{nm} & " + " & ".join(fmt(sR(key, p, b)) for b in range(5)) + r" \\")
    (ROOT / "cmp_reco.tex").write_text("\n".join(L) + "\n")


def main():
    if sys.argv[1:] == ["plots"]:  # redraw figures and tables from compare.json, no bootstrap
        write(json.load(open(ROOT / "compare.json")))
        return
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    res = dict(B=nb, stubs=stubs(nb), reco=reco())
    (ROOT / "compare.json").write_text(json.dumps(res, default=float, indent=1))
    write(res)
    print(json.dumps(res["stubs"]["check_vs_results_g17"]), res["reco"]["plain_kfreco_vs_upgrade_max_rel_diff"], flush=True)


if __name__ == "__main__":
    main()
