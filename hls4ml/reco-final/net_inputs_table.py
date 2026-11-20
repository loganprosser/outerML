"""Every input option tried for the correction nets on the weighted fit, as one table: reco/reco-wnets/eval_features.json (sets A-O and
the two scattering-fit references, report_features.md) and eval_errfeat.json (error-aware sets, report_errfeat.md). One row per
parameter x net size x input set, plus the fit alone. Writes data/net_input_options.csv (all columns) and data/net_input_options.md
(per parameter: test 1 sigma +- seed std / DSPs at each size).

Run from reco-final:  python net_inputs_table.py
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WN = HERE.parent / "reco" / "reco-wnets"
OLD, NEW = (json.loads((WN / f).read_text()) for f in ("eval_features.json", "eval_errfeat.json"))
R = {**OLD["all"], **NEW["all"]}
T5 = ("d0", "z0", "phi", "pt", "eta")
UNIT = dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4")
SIZES = ("4x4", "8x8", "16x16")
# code: (inputs on top of the fit's 5 parameters, uses the hit error matrices, needs the scattering fit G)
SETS = {"A": ("nothing else", 0, 0), "B": ("error sizes + chi2/ndf", 0, 0), "C": ("error sizes + chi2/ndf + residuals", 0, 0),
        "D": ("error sizes + chi2/ndf + inner-hit fits", 0, 0), "E2": ("error sizes + chi2/ndf + residuals + inner-hit fits", 0, 0),
        "F": ("E2 + FastFit minus fit", 0, 0), "O": ("error sizes + chi2/ndf + residuals and inner-hit fits measured from FastFit", 0, 0),
        "D_w": ("error sizes + chi2/ndf + inner-hit fits weighted by the hit errors", 1, 0),
        "E2_w": ("error sizes + chi2/ndf + residuals + weighted inner-hit fits", 1, 0),
        "C_p": ("error sizes + chi2/ndf + residuals divided by the hit errors", 1, 0),
        "B_cov": ("error sizes + chi2/ndf + the fit's own 5x5 error matrix", 1, 0),
        "ALL": ("E2 + weighted inner-hit fits + divided residuals + error matrix", 1, 0),
        "ff_local_cl_eq": ("FastFit inputs + local residuals + error sizes + chi2 of W and G (reference)", 0, 1),
        "ff_all": ("all FastFit-era inputs + W and G minus FastFit + chi2 of W and G (reference)", 0, 1)}
pick = lambda c: (c["set"], c["size"]) if c else None
OLD_PICK = {t: pick(OLD["choice"][t]["chosen"]) for t in T5}
NEW_PICK = {t: pick(NEW["choice"][t]["chosen"]) for t in T5}

rows = []
for t in T5:
    b = OLD["base"][t]
    rows.append(dict(parameter=t, unit=UNIT[t], size="", set="fit alone", inputs="weighted fit, no net", uses_hit_errors="",
                     needs_scattering_fit="", n_inputs="", dsp_net="", dsp_inputs="", dsp_total="", hold_1sigma=round(b["hold"], 4),
                     hold_seed_std="", test_1sigma=round(b["test"], 4), test_seed_std="", test_barrel_1sigma=round(b["test_barrel"], 4),
                     copies="", lr="", picked_old_sets="", picked_all_sets=""))
    for size in SIZES:
        for s, (desc, err, g) in SETS.items():
            c = R.get(f"{t}|{size}|{s}")
            if c is None:
                continue
            rows.append(dict(parameter=t, unit=UNIT[t], size=size, set=s, inputs=desc, uses_hit_errors="yes" if err else "no",
                             needs_scattering_fit="yes" if g else "no", n_inputs=c["n_in"], dsp_net=c["dsp_net"],
                             dsp_inputs="" if c["dsp_feat"] is None else c["dsp_feat"], dsp_total=c["dsp"] if g == 0 else "",
                             hold_1sigma=round(c["hold"], 4), hold_seed_std=round(c["hold_std"], 4), test_1sigma=round(c["test"], 4),
                             test_seed_std=round(c["test_std"], 4), test_barrel_1sigma=round(c["test_barrel"], 4), copies=c["n_seeds"],
                             lr=c["lr"], picked_old_sets="yes" if OLD_PICK[t] == (s, size) else "",
                             picked_all_sets="yes" if NEW_PICK[t] == (s, size) else ""))
with open(HERE / "data" / "net_input_options.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

md = ["# Net input options on the weighted fit",
      "", "Test 1σ (mean prediction of the trained copies) ± the copy-to-copy std of one copy's 1σ / DSPs (net + inputs). All 12,126 "
      "test tracks (z0 prompt, others displaced). * = picked by the cheapest-within-1%-on-holdout rule over the classic sets, "
      "† = the same rule over all sets. Scattering-fit references: net DSPs only (+ G not costed). Source: eval_features.json, "
      "eval_errfeat.json in reco/reco-wnets.", ""]
for t in T5:
    b = OLD["base"][t]
    md += [f"## {t} [{UNIT[t]}], fit alone {b['test']:.4g}", "", "| inputs (+ the fit's 5 parameters) | " + " | ".join(SIZES) + " |",
           "|---|" + "---|" * len(SIZES)]
    for s, (desc, err, g) in SETS.items():
        cells = []
        for size in SIZES:
            c = R[f"{t}|{size}|{s}"]
            mark = ("*" if OLD_PICK[t] == (s, size) else "") + ("†" if NEW_PICK[t] == (s, size) else "")
            cells.append(f"{c['test']:.4g} ± {c['test_std']:.2g} / {c['dsp'] if not g else str(c['dsp_net']) + ' + G'}{mark}")
        md.append(f"| {desc} ({s}) | " + " | ".join(cells) + " |")
    md.append("")
(HERE / "data" / "net_input_options.md").write_text("\n".join(md))
print(len(rows), "rows;", "old picks", OLD_PICK, "new picks", NEW_PICK)
