"""Diagnosis of the weakest cells: bias vs width by |eta| slice (median error and 1 sigma) of the official KF, official + LUT, our row and our row + LUT.
Usage: diag.py TAGS ROW [MODE beam|free]   -> diag_{mode}.md.   Bias = median(estimate - truth); a LUT removes the median per (charge, |eta|, |c|) cell."""
import sys
from pathlib import Path

import numpy as np

import common as K
import report as R

HERE = Path(__file__).resolve().parent
SL = ((0, .4), (.4, .9), (.9, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4))
BINS_ = ((2, 5), (5, 10), (10, 30), (30, 100))


def main():
    tags, row, mode = sys.argv[1].split(","), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "beam"
    D, rows = R.load(tags, "all")
    c = 0 if mode == "beam" else 1
    n = len(D["pt"])
    ev = D["evt"].astype(int)
    P = rows[row][:, c]
    S = np.isfinite(D[f"off{c}_pt"]) & np.isfinite(P).all(1)
    E = {"official KF": R.off_err(D, c), row: R.errs(D, P)}
    po = np.stack([np.sign(P[:, 0]) * 0.3 * 3.8 / (100 * D[f"off{c}_pt"]), D[f"off{c}_eta"], np.zeros(n), np.zeros(n), np.zeros(n)], 1)
    E["official KF + LUT"] = R.with_lut(E["official KF"], po, S, ev)
    E[row + " + LUT"] = R.with_lut(E[row], P, S, ev)
    md = [f"# {mode} mode: bias (median) and 1 sigma (s68) by |eta| slice, row '{row}'\n"]
    pars = ("d0", "z0", "phi", "pt", "eta") if mode == "free" else ("z0", "phi", "pt", "eta")
    for lo, hi in BINS_:
        for p in pars:
            md.append(f"\n{p} [{K.UNIT[p]}], pT {lo}-{hi} GeV: median / 1 sigma\n\n| row | " + " | ".join(f"|eta| {a}-{b}" for a, b in SL) + " |\n|---|" + "---|" * len(SL))
            for nm, e in E.items():
                cells = []
                for a, b in SL:
                    m = S & (D["pt"] >= lo) & (D["pt"] < hi) & (np.abs(D["eta"]) >= a) & (np.abs(D["eta"]) < b)
                    cells.append(f"{np.nanmedian(e[p][m]):+.3g} / {K.s68(e[p][m]):.3g}")
                md.append(f"| {nm} | " + " | ".join(cells) + " |")
    # charge dependence of the phi / pT bias at 2-5 GeV (no LUT)
    md.append(f"\n### median error by charge, pT 2-5 GeV, all |eta| ({mode})\n\n| row | par | q = +1 | q = -1 |\n|---|---|---|---|")
    for nm in ("official KF", row):
        for p in ("phi", "pt", "z0"):
            m = S & (D["pt"] >= 2) & (D["pt"] < 5)
            md.append(f"| {nm} | {p} | " + " | ".join(f"{np.nanmedian(E[nm][p][m & (D['q'] == q)]):+.3g}" for q in (1, -1)) + " |")
    (HERE / f"diag_{mode}.md").write_text("\n".join(md))
    print("\n".join(md[:30]))


if __name__ == "__main__":
    main()
