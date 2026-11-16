"""kf-compare tables. 1 sigma = (P84.13 - P15.87)/2 of (estimate - TP truth); d0 um, z0 mm, phi mrad, pT % of true pT, eta 1e-4.
beam mode: official prompt track (coll 0), ours = prompt stubs with beam line d0 = 0 +- 10 um; free mode: extended track (coll 1), free d0.
Rows on the common muons (every row has a fit). LUT: median error per (charge, |eta| bin 0.2, |c| octile) of the robust-G fit on the TRAINING tracks.
 'LUT A<->B' : table from sample A applied to B and from B applied to A.  'LUT parity' : tables from even-evt tracks of A+B applied to odd-evt tracks and vice versa.
Usage: python report.py [suffix]   (suffix '' or _m0.25 / _m4 for the material-scale runs; needs kfc_{A,B}{suffix}.npz and gun17 fits_{A,B}.npz for the row (3) check)
Writes report{suffix}.json and tables{suffix}.md."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G17 = HERE.parent / "l1-vs-offline" / "gun17" / "fits"
if not G17.exists():
    G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
PT = (2, 5, 10, 30, 65, 100, 135, np.inf)
BINS = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}" for lo, hi in zip(PT[:-1], PT[1:])]
PAR = ("d0", "z0", "phi", "pt", "eta")
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4")
REG = {"all": lambda e: np.ones(len(e), bool), "barrel": lambda e: np.abs(e) < 0.9, "transition": lambda e: (np.abs(e) >= 0.9) & (np.abs(e) < 1.6),
       "endcap": lambda e: np.abs(e) >= 1.6}
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def s68(e):
    e = e[np.isfinite(e)]
    return float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2) if len(e) >= 20 else np.nan


def errs(D, p, sign_d0=-1.0):
    c, eta, phi, d0, z0 = p.T
    return dict(d0=1e4 * (d0 - sign_d0 * D["d0h"]), z0=10 * (z0 - D["z0h"]), phi=1e3 * wrap(phi - D["phi"]), pt=100 * (1 / np.abs(c) / D["pt"] - 1), eta=1e4 * (eta - D["eta"]))


def off_err(D, c):
    g = lambda k: D[f"off{c}_{k}"]
    return dict(d0=1e4 * (g("d0") - D["d0h"]) if c == 1 else np.full(len(D["pt"]), np.nan), z0=10 * (g("z0") - D["z0h"]), phi=1e3 * wrap(g("phi") - D["phi"]),
                pt=100 * (g("pt") / D["pt"] - 1), eta=1e4 * (g("eta") - D["eta"]))


def lut(e_tr, p_tr, p_te):
    ok = np.isfinite(e_tr) & np.isfinite(p_tr).all(1)
    if not ok.any():
        return np.zeros(len(p_te))
    edges = np.quantile(np.abs(p_tr[ok, 0]), np.linspace(0, 1, 9)[1:-1])
    key = lambda p: (np.nan_to_num(p[:, 0]) > 0) * 1000 + np.minimum(np.nan_to_num(np.abs(p[:, 1])) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.nan_to_num(np.abs(p[:, 0])))
    k, y = key(p_tr[ok]), e_tr[ok]
    m = {u: float(np.median(y[k == u])) for u in np.unique(k)}
    return np.array([m.get(u, 0.0) for u in key(p_te)])


def corrected(e, m, t):
    return 100 * ((1 + e / 100) / (1 + m / 100) - 1) if t == "pt" else e - m


def load():
    D = {}
    for n in "AB":
        f = np.load(HERE / f"kfc_{n}{SUF}.npz")
        for k in f.files:
            D.setdefault(k, []).append(f[k])
        D.setdefault("sample", []).append(np.full(len(f["pt"]), n))
    return {k: np.concatenate(v) for k, v in D.items()}


def main():
    D = load()
    n = len(D["pt"])
    out, md = {}, []
    names = ["official", "official + LUT (parity)", "plain W", "robust W (= gun17 row 3)", "plain G", "robust G (W-chi2 drop)", "robust G", "robust G + LUT (A<->B)",
             "robust G + LUT (parity, A+B)", "plain G + LUT (parity, A+B)"]
    # reproduction of gun17 row (3)
    ref = {}
    for s in "AB":
        ref[s] = np.load(G17 / f"fits_{s}.npz")["res"]
    R3 = np.concatenate([ref[s][:, :, 2] for s in "AB"])  # [N, coll, mode, 5]
    repro = {}
    for mode, c, im in (("beam", 0, 1), ("free", 1, 0)):
        a, b = D["res"][:, c, 1], R3[:, c, im]
        both = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        d = np.abs(a - b)[both]
        repro[mode] = dict(n_both=int(both.sum()), n_mine_only=int((np.isfinite(a).all(1) & ~np.isfinite(b).all(1)).sum()), n_ref_only=int((~np.isfinite(a).all(1) & np.isfinite(b).all(1)).sum()),
                           max_abs_diff=d.max(0).tolist(), frac_identical=float((d.max(1) == 0).mean()))
    out["reproduction"] = repro
    for mode, c in (("beam", 0), ("free", 1)):
        S = np.isfinite(D[f"off{c}_pt"])
        P = {v: D["res"][:, c, v] for v in range(5)}
        E = {"official": off_err(D, c), "plain W": errs(D, P[0]), "robust W (= gun17 row 3)": errs(D, P[1]), "plain G": errs(D, P[2]), "robust G (W-chi2 drop)": errs(D, P[3]),
             "robust G": errs(D, P[4])}
        common = S & np.all([np.isfinite(P[v]).all(1) for v in range(5)], axis=0)
        smp, ev = D["sample"], D["evt"]

        def luts(base, pb):
            """LUT on `base` errors (keyed by fit params pb): A<->B and event-parity versions"""
            ab, par = {t: np.full(n, np.nan) for t in PAR}, {t: np.full(n, np.nan) for t in PAR}
            for t in PAR:
                for tr, te in (("A", "B"), ("B", "A")):
                    mtr, mte = common & (smp == tr), common & (smp == te)
                    ab[t][mte] = corrected(base[t][mte], lut(np.where(mtr, base[t], np.nan), pb, pb[mte]), t)
                for p_ in (0, 1):
                    mtr, mte = common & (ev % 2 == p_), common & (ev % 2 != p_)
                    par[t][mte] = corrected(base[t][mte], lut(np.where(mtr, base[t], np.nan), pb, pb[mte]), t)
            return ab, par
        E["robust G + LUT (A<->B)"], E["robust G + LUT (parity, A+B)"] = luts(E["robust G"], P[4])
        E["plain G + LUT (parity, A+B)"] = luts(E["plain G"], P[2])[1]
        # official + LUT: keys from the official track's own |c| = 0.3 B / (100 pT) and eta; the charge sign is taken from our robust-G fit (the dump has no official charge)
        po = np.stack([np.sign(P[4][:, 0]) * 0.3 * 3.8 / (100 * D[f"off{c}_pt"]), D[f"off{c}_eta"], np.zeros(n), np.zeros(n), np.zeros(n)], 1)
        E["official + LUT (parity)"] = luts(E["official"], po)[1]
        tab = {"n_muons": int(S.sum()), "n_common": int(common.sum()), "rows": {}}
        for name in names:
            tab["rows"][name] = {f"{p}|{g}|{BINS[b]}": s68(E[name][p][common & REG[g](D["eta"]) & (D["pt"] >= lo) & (D["pt"] < hi)])
                                 for p in PAR for g in REG for b, (lo, hi) in enumerate(zip(PT[:-1], PT[1:]))}
        tab["n_bins"] = {f"{g}|{BINS[b]}": int((common & REG[g](D["eta"]) & (D["pt"] >= lo) & (D["pt"] < hi)).sum()) for g in REG for b, (lo, hi) in enumerate(zip(PT[:-1], PT[1:]))}
        out[mode] = tab
        for g in REG:
            md.append(f"\n### mode {mode} ({'prompt track stubs, beam line' if mode == 'beam' else 'extended track stubs, free d0'}), |eta| {g}; {tab['n_muons']} muons with an official genuine track, {tab['n_common']} common\n")
            md.append("muons per bin: " + ", ".join(f"{b}: {tab['n_bins'][f'{g}|{b}']}" for b in BINS) + "\n")
            for p in (("z0", "phi", "pt", "eta") if mode == "beam" else ("d0", "z0", "phi", "pt", "eta")):
                md.append(f"\n{p} [{UNIT[p]}]\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                for name in names:
                    md.append(f"| {name} | " + " | ".join(f"{tab['rows'][name][f'{p}|{g}|{b}']:.4g}" for b in BINS) + " |")
    S0 = np.isfinite(D["off0_pt"])
    md.append("\n### median pT error [%] (pT 2-5 GeV, beam mode) by |eta| slice\n\n| |eta| | muons | official | plain W | plain G | robust G |\n|---|---|---|---|---|")
    ee = {"official": off_err(D, 0)["pt"], "plain W": errs(D, D["res"][:, 0, 0])["pt"], "plain G": errs(D, D["res"][:, 0, 2])["pt"], "robust G": errs(D, D["res"][:, 0, 4])["pt"]}
    for lo, hi in ((0, .4), (.4, .9), (.9, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4)):
        m = S0 & (D["pt"] >= 2) & (D["pt"] < 5) & (np.abs(D["eta"]) >= lo) & (np.abs(D["eta"]) < hi)
        md.append(f"| {lo}-{hi} | {int(m.sum())} | " + " | ".join(f"{np.nanmedian(ee[k][m]):+.2f} (s68 {s68(ee[k][m]):.2f})" for k in ee) + " |")
    (HERE / f"report{SUF}.json").write_text(json.dumps(out, indent=1))
    (HERE / f"tables{SUF}.md").write_text("\n".join(md))
    print(json.dumps(repro, indent=1))
    print({m: (out[m]["n_muons"], out[m]["n_common"]) for m in ("beam", "free")})


if __name__ == "__main__":
    main()
