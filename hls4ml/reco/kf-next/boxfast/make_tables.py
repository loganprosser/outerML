"""tables from results_boxfast_{g17,pu}.json -> tables_boxfast.md (1 sigma at 2-5, 10-30, >=135 GeV; z0 mm, eta 1e-4, pT %, phi mrad, d0 um; W/T/L)"""
import json
G, P = json.load(open("results_boxfast_g17.json")), json.load(open("results_boxfast_pu.json"))
PRI = G["primary"] + " + LUT"
BINS = ("2-5", "10-30", ">=135")
REGS = ("all", "barrel", "transition", "endcap")
FAM = ["ep/tab/both", "ep/tab/both/lut0.25", "ep/tab/both/lut0.5", "ep/tab/ps", "ep/tab/2s", "ep/exact/both", "naive/tab/both", "naive/full/both"]
REFROWS = ["official KF", "gigafit + Lorentz + LUT", "improved KF + LUT", "kf-holistic final + test-fitted LUT", "holistic Gaussian (rerun) + LUT", "box sampler eps0.1 + LUT"]
ROWS = REFROWS + [f"bf {f} it{k} + LUT" for f in FAM[:3] for k in (1, 2, 3)] + [f"bf {f} it1 + LUT" for f in FAM[3:]] + [G["primary"], "Cramer-Rao limit (L4m)"]
out = []


def tab(R, mode, p, bins, regs, rows, title):
    s = R[mode]["sigma"]
    out.append(f"\n{title}\n")
    out.append("| row | " + " | ".join(f"{g} {b}" for g in regs for b in bins) + " |\n|---|" + "---|" * (len(regs) * len(bins)))
    for r in rows:
        if r in s:
            out.append(f"| {r} | " + " | ".join(f"{s[r][f'{p}|{g}|{b}']:.4g}" for g in regs for b in bins) + " |")


for nm, R in (("gun17", G), ("PU200", P)):
    rows = [r for r in ROWS if r in R["beam"]["sigma"]]
    out.append(f"\n## {nm}: 1 sigma, pT bins in GeV\n")
    for p, u in (("z0", "mm"), ("eta", "1e-4")):
        tab(R, "beam", p, BINS, ("all",), rows, f"### {p} [{u}], all |eta| (beam mode)")
        tab(R, "beam", p, BINS, REGS[1:], rows, f"### {p} [{u}], per |eta| region (beam mode)")
    tab(R, "beam", "pt", ("2-5", ">=135"), ("all",), rows, "### pT [% of pT], all |eta|")
    tab(R, "beam", "phi", ("2-5", ">=135"), ("all",), rows, "### phi [mrad], all |eta|")
    tab(R, "free", "d0", ("2-5", "10-30", ">=135"), ("all",), [r for r in rows if r in R["free"]["sigma"]], "### d0 [um], all |eta| (free mode)")
    nol = ["holistic Gaussian (rerun)"] + [f"bf {f} it1" for f in FAM]
    for p, u in (("z0", "mm"), ("eta", "1e-4")):
        tab(R, "beam", p, BINS, ("all",), [r for r in nol if r in R["beam"]["sigma"]], f"### {p} [{u}], all |eta|, WITHOUT the calibration LUT (iteration 1)")
    out.append(f"\n### W/T/L (paired bootstrap 95 %, B = {R['B']}; W = row better)\n")
    for mode, nc in (("beam", 112), ("free", 28)):
        refs = [r for r in REFROWS[:-1] if f"{PRI} vs {r}" in R[mode]["wtl"]] + (["box sampler eps0.1 + LUT"] if f"{PRI} vs box sampler eps0.1 + LUT" in R[mode]["wtl"] else [])
        out.append(f"{mode} ({nc} cells)\n\n| row | " + " | ".join(f"vs {r}" for r in refs) + " |\n|---|" + "---|" * len(refs))
        for r in [k.split(" vs ")[0] for k in R[mode]["wtl"] if k.endswith("vs " + refs[0])]:
            out.append(f"| {r} | " + " | ".join("{W}/{T}/{L}".format(**R[mode]["wtl"][f"{r} vs {f}"]["count"]) if f"{r} vs {f}" in R[mode]["wtl"] else "-" for f in refs) + " |")
        if mode == "beam":
            out.append("\nper parameter (28 cells each; z0 / phi / pT / eta) of the primary row:\n\n| ref | z0 | phi | pt | eta |\n|---|---|---|---|---|")
            for f in refs:
                wp = R[mode]["wtl_param"][f"{PRI} vs {f}"]
                out.append(f"| {f} | " + " | ".join("{W}/{T}/{L}".format(**wp[q]) for q in ("z0", "phi", "pt", "eta")) + " |")
        out.append("")
    out.append(f"notes beam: {R['beam']['notes']}; free: {R['free']['notes']}\n")
open("tables_boxfast.md", "w").write("\n".join(out))
print("\n".join(out))
