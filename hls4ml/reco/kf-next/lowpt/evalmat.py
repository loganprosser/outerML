"""kf-next/lowpt: score mat_{A,B}.npz rows (matfit.py) with the kf-holistic report machinery: errors, parity cross-fitted LUT, paired bootstrap (400) per cell
(7 pT bins x 4 |eta| regions; beam mode z0/phi/pT/eta = 112 cells, free mode d0 = 28 cells) against the base row.  -> evalmat.md, evalmat.json
usage: bash run.sh evalmat.py [PREFIX=mat]"""
import json
import sys
from pathlib import Path

import numpy as np

import common as K
import report as RP

HERE = Path(__file__).resolve().parent
PRE = sys.argv[1] if len(sys.argv) > 1 else "mat"


def main():
    Z = [np.load(HERE / f"{PRE}_{n}.npz") for n in "AB"]
    rows = list(map(str, Z[0]["rows"]))
    D = {k: np.concatenate([z[k] for z in Z]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    res = np.concatenate([z["res"] for z in Z])
    ev = D["evt"]
    E = {}
    for c, pars in ((0, ("z0", "phi", "pt", "eta")), (1, ("d0",))):
        common = np.isfinite(res[:, c, :, 0]).all(1)
        for r, nm in enumerate(rows):
            P = res[:, c, r]
            e = RP.errs(D, np.nan_to_num(P, nan=1.0))
            e = {t: np.where(common, v, np.nan) for t, v in e.items()}
            el = RP.with_lut(e, P, common, ev)
            for t in pars:
                E.setdefault(nm, {})[t] = el[t]
    md, js = [], {}
    rng = np.random.default_rng(5)
    base = rows[0]
    md.append("1 sigma with the LUT, all |eta| (pT % of pT, z0 mm, phi mrad, eta 1e-4, d0 um)\n")
    md.append("| row | " + " | ".join(f"{t} {b}" for t in ("pt", "z0", "phi", "eta", "d0") for b in ("2-5", "5-10", ">=135")) + " |")
    md.append("|---|" + "---|" * 15)
    for nm in rows:
        vals = []
        for t in ("pt", "z0", "phi", "eta", "d0"):
            for b in (0, 1, 6):
                m = RP.cell_mask(D, "all", b)
                vals.append(K.s68(E[nm][t][m]))
        js[nm] = vals
        md.append(f"| {nm} | " + " | ".join(f"{v:.4g}" for v in vals) + " |")
    md.append("\nbetter / tie / worse against the base row (paired bootstrap, 95 %): beam 112 cells, d0 28 cells; per parameter in brackets\n")
    for nm in rows[1:]:
        tot = {"beam": [0, 0, 0], "d0": [0, 0, 0]}
        per = {}
        for t in ("z0", "phi", "pt", "eta", "d0"):
            per[t] = [0, 0, 0]
            for g in ("all", "barrel", "transition", "endcap"):
                for b in range(7):
                    m = RP.cell_mask(D, g, b)
                    v = RP.verdict(RP.boot(E[nm][t][m], E[base][t][m], rng))
                    k = "WTL".index(v)
                    per[t][k] += 1
                    tot["d0" if t == "d0" else "beam"][k] += 1
        js["wtl|" + nm] = dict(tot=tot, per=per)
        md.append(f"- {nm}: beam {'/'.join(map(str, tot['beam']))}, d0 {'/'.join(map(str, tot['d0']))} (" + ", ".join(f"{t} {'/'.join(map(str, v))}" for t, v in per.items()) + ")")
    # pT per bin, all regions, for every row
    md.append("\npT 1 sigma [% of pT] with the LUT by bin, per region\n")
    for g in ("all", "barrel", "transition", "endcap"):
        md.append(f"\n{g}\n\n| row | " + " | ".join(K.BINS) + " |\n|---|" + "---|" * 7)
        for nm in rows:
            md.append(f"| {nm} | " + " | ".join(f"{K.s68(E[nm]['pt'][RP.cell_mask(D, g, b)]):.3f}" for b in range(7)) + " |")
    Path(HERE / f"eval{PRE}.md").write_text("\n".join(md) + "\n")
    Path(HERE / f"eval{PRE}.json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
