"""kf-next/lowpt: does a second bias table on (|eta| bin 0.05 x z0 bin), applied after the standard LUT, recover the field-map term (synth2: field adds
0.97 -> 1.00 % at 2-5 GeV, endcap 1.46 -> 1.64 %)?  Fit: kf-holistic final, beam mode.  Second table: median of the LUT-corrected pT error per (|eta| // 0.05,
z0 < -5 / -5..5 / > 5 cm of the fit), all pT pooled (a field bias is a relative pT bias), event-parity cross-fitted like the LUT.  0 DSP (table lookup).
-> lutfine.md.  Run: bash run.sh lutfine.py"""
from pathlib import Path

import numpy as np

import common as K
import report as RP

HERE = Path(__file__).resolve().parent
HOL = HERE.parents[1] / "kf-holistic"


def main():
    H = [np.load(HOL / f"hol_{n}_final.npz") for n in "AB"]
    D = {k: np.concatenate([h[k] for h in H]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    r = list(map(str, H[0]["rows"])).index("P2 pre-kink 0.08 at 8cm")
    P = np.concatenate([h["res"][:, 0, r] for h in H])
    common = np.isfinite(P).all(1)
    e = RP.errs(D, np.nan_to_num(P, nan=1.0))
    e = {t: np.where(common, v, np.nan) for t, v in e.items()}
    E1 = RP.with_lut(e, P, common, D["evt"])["pt"]
    key = np.minimum(np.abs(P[:, 1]) // 0.05, 49).astype(int) * 3 + np.searchsorted([-5.0, 5.0], np.nan_to_num(P[:, 4]))
    E2 = np.full(len(E1), np.nan)
    ev = D["evt"]
    for par in (0, 1):
        tr, te = common & (ev % 2 == par), common & (ev % 2 != par)
        tab = {k: np.median(E1[tr & (key == k)]) for k in np.unique(key[tr])}
        m = np.array([tab.get(k, 0.0) for k in key[te]])
        E2[te] = RP.corrected(E1[te], m, "pt")
    rng = np.random.default_rng(9)
    md = ["| region | table | " + " | ".join(K.BINS) + " |", "|---|---|" + "---|" * 7]
    wtl = [0, 0, 0]
    for g in ("all", "barrel", "transition", "endcap"):
        for nm, X in (("LUT", E1), ("LUT + (eta 0.05 x z0) table", E2)):
            md.append(f"| {g} | {nm} | " + " | ".join(f"{K.s68(X[RP.cell_mask(D, g, b) & common]):.3f}" for b in range(7)) + " |")
        for b in range(7):
            m = RP.cell_mask(D, g, b) & common
            wtl["WTL".index(RP.verdict(RP.boot(E2[m], E1[m], rng)))] += 1
    md.append(f"\npT cells, second table vs LUT only (paired bootstrap 95 %): {wtl[0]} better / {wtl[1]} tie / {wtl[2]} worse of 28")
    Path(HERE / "lutfine.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
