"""mk_report.py g17|pu -> tables_linear_{test}.md from results_linear_{test}.json"""
import json, sys
test = sys.argv[1]; r = json.load(open(f"results_linear_{test}.json"))
P = [("pt", "beam", "pT [% of pT]"), ("z0", "beam", "z0 [mm]"), ("phi", "beam", "phi [mrad]"), ("eta", "beam", "eta [1e-4]"), ("d0", "free", "d0 [um]")]
mine = [n for n in r["cfg"]]
rows = ["official KF", "gigafit + Lorentz + LUT", "improved KF + LUT", "kf-holistic final + test-fitted LUT", "Cramer-Rao limit (L4m)"] + [x for n in mine for x in (n, n + " + LUT")]
def g(row, p, mode, cell):
    d = r[mode]["sigma"].get(row); return d.get(f"{p}|all|{cell}") if d else None
L = [f"### 1 sigma (68 % half-width), all |eta|, test = {test}", "", "| row | " + " | ".join(f"{n} 2-5 GeV | {n} >=135 GeV" for _, _, n in P) + " |", "|---|" + "---|" * (2 * len(P))]
for row in rows:
    c = []
    for p, mode, _ in P:
        for cell in ("2-5", ">=135"):
            v = g(row, p, mode, cell); c.append("-" if v is None else f"{v:.4g}")
    L.append(f"| {row} | " + " | ".join(c) + " |")
L += ["", f"### W/T/L of the row + LUT vs references (paired bootstrap 95 %, B = {r['B']}): beam 112 cells (pT, z0, phi, eta), d0 28 cells", "", "| row | vs | beam W/T/L | d0 W/T/L |", "|---|---|---|---|"]
for n in mine:
    for ref in ("improved KF + LUT", "kf-holistic final + test-fitted LUT", "gigafit + Lorentz + LUT", "official KF"):
        k = f"{n} + LUT vs {ref}"
        b, f = r["beam"]["wtl"].get(k), r["free"]["wtl"].get(k)
        fmt = lambda x: "-" if x is None else "/".join(str(x["count"][v]) for v in "WTL")
        L.append(f"| {n} + LUT | {ref} | {fmt(b)} | {fmt(f)} |")
L += ["", "### DSP (mults per track counted as cost_gf.py; ceil(mults x 22/108)) and constants", "", "| row | mults | DSP | sectors (beam: stage1, corrections) | constants beam | constants free (d0 net) | unseen-sector muons beam |", "|---|---|---|---|---|---|---|"]
for n in mine:
    d = r["dsp"][n]; ib, i_f = r["beam"]["info"][n], r["free"]["info"][n]
    L.append(f"| {n} | {d['mults']} | {d['dsp']} | {ib['nsec']} | {ib['nconst']} | {i_f['nconst']} | {ib['unseen']:.4f} |")
open(f"tables_linear_{test}.md", "w").write("\n".join(L)); print("\n".join(L))
