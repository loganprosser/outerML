"""markdown tables from results_boxcheap_{g17,pu}.json (pure python): 1 sigma at 2-5 / 10-30 / >=135 GeV for all five parameters (all |eta|), z0 and eta per region, W/T/L (beam 112 cells, d0 28 cells, per parameter).
usage: make_tables_bc.py > tables_boxcheap.md"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BINS = ["2-5", "10-30", ">=135"]
ALLB = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
REG = ["all", "barrel", "transition", "endcap"]
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
PRIM = ["A1 GN, EP, GN (primary)", "A2 GN, GN, EP, GN (primary)", "B1 K4 RTS + EP table cavity + outside-in pass (primary)", "B2 K4c + inline EP, 5d cavity incl. own module (primary)"]
REFROWS = ["official KF", "gigafit + Lorentz + LUT", "improved KF + LUT", "kf-holistic final + test-fitted LUT", "holistic Gaussian (rerun) + LUT", "boxfast primary + LUT"]
LIM = "Cramer-Rao limit (L4m)"


def rows_for(r):
    mine = [n + " + LUT" for n in r["beam"]["rows"] if n not in ("holistic Gaussian (rerun)", "boxfast primary")]
    mine_raw = [n for n in r["beam"]["rows"] if n not in ("holistic Gaussian (rerun)", "boxfast primary")]
    return REFROWS, mine, mine_raw


def fmt(v):
    return "-" if v is None or v != v else f"{v:.4g}"


def get(r, mode, row, p, g, b):
    return r[mode]["sigma"].get(row, {}).get(f"{p}|{g}|{b}")


def tables(r, title):
    ref, mine, raw = rows_for(r)
    out = [f"## {title}\n"]
    n = r["beam"]["notes"]
    out.append(f"muons common to all rows: beam {n['n_common']}, free {r['free']['notes']['n_common']}\n")
    cols = [(p, b) for p in ("pt", "z0", "phi", "eta", "d0") for b in BINS]
    out.append("### 1 sigma, all |eta| (beam muons for pT, z0, phi, eta; free muons for d0)\n")
    out.append("| row | " + " | ".join(f"{p} {b} GeV [{UNIT[p]}]" for p, b in cols) + " |\n|---|" + "---|" * len(cols))
    for row in ref + mine + [LIM]:
        v = [fmt(get(r, "beam" if p != "d0" else "free", row, p, "all", b)) for p, b in cols]
        out.append(f"| {row} | " + " | ".join(v) + " |")
    out.append("\nrows without the calibration LUT (raw fit output): z0 / eta\n")
    out.append("| row | " + " | ".join(f"{p} {b} GeV" for p in ("z0", "eta") for b in BINS) + " |\n|---|" + "---|" * 6)
    for row in raw:
        out.append(f"| {row} | " + " | ".join(fmt(get(r, "beam", row, p, "all", b)) for p in ("z0", "eta") for b in BINS) + " |")
    for p in ("z0", "eta"):
        out.append(f"\n### {p} [{UNIT[p]}] per |eta| region (beam)\n")
        cols2 = [(g, b) for g in REG[1:] for b in BINS]
        out.append("| row | " + " | ".join(f"{g} {b}" for g, b in cols2) + " |\n|---|" + "---|" * len(cols2))
        for row in ref + mine + [LIM]:
            out.append(f"| {row} | " + " | ".join(fmt(get(r, "beam", row, p, g, b)) for g, b in cols2) + " |")
    out.append("\n### z0 and eta, all pT bins, all |eta| (beam)\n")
    for p in ("z0", "eta"):
        out.append(f"\n{p} [{UNIT[p]}]\n\n| row | " + " | ".join(ALLB) + " |\n|---|" + "---|" * len(ALLB))
        for row in ref + mine + [LIM]:
            out.append(f"| {row} | " + " | ".join(fmt(get(r, "beam", row, p, "all", b)) for b in ALLB) + " |")
    out.append("\n### W/T/L (paired bootstrap 95 %, harness code; beam 112 cells = 4 parameters x 28; d0 free 28 cells); W = row better\n")
    for refname in ("improved KF + LUT", "boxfast primary + LUT", "kf-holistic final + test-fitted LUT", "holistic Gaussian (rerun) + LUT"):
        out.append(f"\nvs {refname}\n\n| row | beam 112 | z0 | phi | pT | eta | d0 (28) |\n|---|---|---|---|---|---|---|")
        for row in mine:
            k = f"{row} vs {refname}"
            if k not in r["beam"]["wtl"]:
                continue
            b, f = r["beam"]["wtl"][k]["count"], r["free"]["wtl"][k]["count"]
            pp = r["beam"]["wtl_param"][k]
            out.append(f"| {row} | {b['W']}/{b['T']}/{b['L']} | " + " | ".join("{W}/{T}/{L}".format(**pp[p]) for p in ("z0", "phi", "pt", "eta")) + " | {W}/{T}/{L} |".format(**f))
    return "\n".join(out)


if __name__ == "__main__":
    for t, title in (("g17", "gun17"), ("pu", "PU200 (nothing refitted)")):
        f = HERE / f"results_boxcheap_{t}.json"
        if f.exists():
            print(tables(json.load(open(f)), title) + "\n")
