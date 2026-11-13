"""gun17 tables: 1 sigma (P84.13 - P15.87) / 2 of (estimate - TP truth), official vs fits (1)-(5), per pT bin and |eta| group, two modes:
 beam : muons with a genuine official PROMPT track (best chi2red); ours with the beam line d0 = 0 +- 10 um; official = prompt collection
 free : muons with a genuine official EXTENDED track; ours with free d0; official = extended collection
Units: d0 um, z0 mm, phi mrad, pT %, eta 1e-4. d0 truth: -d0_helix is the pca_dxy sign convention of our fit (fitlib), the official d0 is compared with d0_helix.
Writes report.json and report.md.  Run: python report.py (any python with numpy)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PT = (2, 5, 10, 30, 65, 100, 135, np.inf)
BINS = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}" for lo, hi in zip(PT[:-1], PT[1:])]
PAR = ("d0", "z0", "phi", "pt", "eta")
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4")
ROWS = ("official", "(1) rechits, both sensors", "(2) rechits, lower only", "(3) official stubs, raw positions", "(4) official stubs, corrected positions",
        "(5) (4) + bend pseudo-hit")
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def s68(e):
    e = e[np.isfinite(e)]
    return float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2) if len(e) >= 20 else np.nan


def load():
    D = {}
    for n in "AB":
        f = np.load(HERE / f"fits_{n}.npz")
        for k in f.files:
            D.setdefault(k, []).append(f[k])
    return {k: np.concatenate(v) for k, v in D.items()}


def ours_err(D, p, sign_d0):
    c, eta, phi, d0, z0 = p.T
    return dict(d0=1e4 * (d0 - sign_d0 * D["d0h"]), z0=10 * (z0 - D["z0h"]), phi=1e3 * wrap(phi - D["phi"]),
                pt=100 * (1 / np.abs(c) / D["pt"] - 1), eta=1e4 * (eta - D["eta"]))


def off_err(D, c):
    g = lambda k: D[f"off{c}_{k}"]
    return dict(d0=1e4 * (g("d0") - D["d0h"]) if c == 1 else np.full(len(D["pt"]), np.nan), z0=10 * (g("z0") - D["z0h"]), phi=1e3 * wrap(g("phi") - D["phi"]),
                pt=100 * (g("pt") / D["pt"] - 1), eta=1e4 * (g("eta") - D["eta"]))


def main():
    D = load()
    eta_g = {"all": np.ones(len(D["pt"]), bool), "barrel": np.abs(D["eta"]) < 0.9}
    out = {}
    for mode, c, im in (("beam", 0, 1), ("free", 1, 0)):
        S = np.isfinite(D[f"off{c}_pt"])
        E = {"official": off_err(D, c)}
        for v, name in enumerate(ROWS[1:]):
            cc = c if v >= 2 else 0
            E[name] = ours_err(D, D["res"][:, cc, v, im], -1.0)
        tab = {"n_muons": int(S.sum()), "rows": {}, "failed": {}, "median": {}}
        for name, e in E.items():
            tab["rows"][name] = {}
            for p in PAR:
                for gname, gm in eta_g.items():
                    for b, (lo, hi) in enumerate(zip(PT[:-1], PT[1:])):
                        m = S & gm & (D["pt"] >= lo) & (D["pt"] < hi)
                        tab["rows"][name][f"{p}|{gname}|{BINS[b]}"] = s68(e[p][m])
            tab["failed"][name] = int((S & ~np.isfinite(e["z0"])).sum())
            tab["median"][name] = {p: float(np.nanmedian(e[p][S])) for p in PAR}
        # same muons for every row: those where every variant has a fit (the common set), official recomputed on it
        common = S.copy()
        for name, e in E.items():
            common &= np.isfinite(e["z0"])
        tab["n_common"] = int(common.sum())
        tab["common"] = {name: {f"{p}|{g}|{BINS[b]}": s68(e[p][common & gm & (D["pt"] >= lo) & (D["pt"] < hi)]) for p in PAR for g, gm in eta_g.items()
                                for b, (lo, hi) in enumerate(zip(PT[:-1], PT[1:]))} for name, e in E.items()}
        out[mode] = tab
    (HERE / "report.json").write_text(json.dumps(out, indent=1))
    md = []
    for mode, tab in out.items():
        for key, title in (("common", "common muons (every row fitted)"), ("rows", "all muons of the set")):
            for g in ("all", "barrel"):
                md.append(f"\n### mode {mode}, {title}, |eta| {g}; {tab['n_muons']} muons with an official genuine track, {tab['n_common']} common\n")
                for p in PAR:
                    md.append(f"\n{p} [{UNIT[p]}]\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                    for name in ROWS:
                        v = tab[key][name]
                        md.append(f"| {name} | " + " | ".join(f"{v[f'{p}|{g}|{b}']:.4g}" for b in BINS) + " |")
    (HERE / "report.md").write_text("\n".join(md))
    for mode, tab in out.items():
        print(mode, "muons", tab["n_muons"], "common", tab["n_common"], "failed", tab["failed"])
        print(" medians", {k: {p: round(x, 3) for p, x in v.items()} for k, v in tab["median"].items()})


if __name__ == "__main__":
    main()
