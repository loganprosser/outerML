"""kf-pileup: collect the analysis json files into results.json and print the numbers used in report.md (local, numpy only)."""
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
BINS = ["2-5", "5-10", "10-30", "30-65", "65-100", "100-135", ">=135"]
out = {}
for S in ("pu_mu", "tt", "lowpt"):
    o = out[S] = {}
    for part in ("all", "odd", "even"):
        r = json.load(open(H / f"{S}_{part}.json"))
        o[part] = {m: dict(n_official=r[m]["n_official"], n_common=r[m]["n_common"], grid_summary=r[m]["grid_summary"], rowcmp=r[m].get("rowcmp_summary")) for m in ("beam", "free")}
        if part == "all":
            o["n_signal_tp"] = r["n_tp"]
            for m in ("beam", "free"):
                rows = r[m]["rows"]
                ncell = r[m]["n_cell"]
                pop = [k for k, v in ncell.items() if v >= 20]
                o[f"{m}_populated_cells_per_param"] = len(pop)
                a, b = rows["final + LUT"], rows["final + LUT (gun17 frozen)"]
                ratios = np.array([b[k] / a[k] for k in a if ncell[k.split("|", 1)[1]] >= 20 and np.isfinite(a[k]) and np.isfinite(b[k]) and a[k] > 0])
                o[f"{m}_generalization_gap"] = dict(n=len(ratios), median=float(np.median(ratios)), p5=float(np.percentile(ratios, 5)), p95=float(np.percentile(ratios, 95)), max=float(ratios.max()), min=float(ratios.min()),
                                                    frac_within_2pct=float((np.abs(ratios - 1) < 0.02).mean()))
                o[f"{m}_rows"] = rows
                o[f"{m}_median"] = r[m]["median"]
                o[f"{m}_n_cell"] = ncell
    for k in ("wrong",):
        f = H / f"{S}_wrong.json"
        if f.exists():
            o[k] = json.load(open(f))
for f, k in (("pu_mu_effake.json", "pu_mu_effake_A"), ("pu_mu_effake_B.json", "pu_mu_effake_B"), ("tt_effake.json", "tt_effake")):
    if (H / f).exists():
        out[k] = json.load(open(H / f))
json.dump(out, open(H / "results.json", "w"), default=float)
if __name__ == "__main__":
    for S in ("pu_mu", "tt", "lowpt"):
        o = out[S]
        print("=====", S, "signal TPs", o["n_signal_tp"])
        for part in ("all", "odd", "even"):
            for m in ("beam", "free"):
                g = o[part][m]["grid_summary"]
                print(part, m, "n", o[part][m]["n_common"], {k.replace(" (gun17 frozen)", "~F").replace("official KF + LUT (fairness)", "KF+LUT"): f"{v['W']}/{v['T']}/{v['L']}" for k, v in g.items()})
        for m in ("beam", "free"):
            print(m, "populated cells(>=20 TPs) per param (region x pT):", o[f"{m}_populated_cells_per_param"], "gap", o[f"{m}_generalization_gap"])
