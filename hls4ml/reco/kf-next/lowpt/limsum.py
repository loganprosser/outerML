"""kf-next/lowpt: lim5 sets against the measured fit (kf-holistic final + LUT, beam mode for z0/phi/pT/eta, free for d0).
Limit 1 sigma = 1 sigma of the mixture of the per-muon Gaussians (kf-limit report_limit.mix1s).  -> limsum.md, limsum.json.  Run: bash run.sh limsum.py"""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

import common as K
import report as RP

HERE = Path(__file__).resolve().parent
HOL = HERE.parents[1] / "kf-holistic"
Q84 = 0.8413447460685429
SIGU = dict(d0=1.0, z0=1e-3, phi=1.0, pt=1.0, eta=1.0)  # pT: sig_ff gives sigma_c / |c|; mix1s converts to % of pT
COL = dict(d0=0, z0=1, phi=2, pt=3, eta=4)
PFX = __import__("sys").argv[1] if len(__import__("sys").argv) > 1 else "lim5"  # lim5 -> limsum.md (kept as lim5sum.md), lim6 -> lim6sum.md


def mix1s(sig, par):
    sig = sig[np.isfinite(sig)]
    if len(sig) < 20:
        return np.nan
    lo, hi = 0.0, 4 * sig.max()
    for _ in range(45):
        x = 0.5 * (lo + hi)
        if ndtr(x / sig).mean() < Q84:
            lo = x
        else:
            hi = x
    return float(100 * x / (1 - x * x)) if par == "pt" else float(x)


def main():
    Z = [np.load(HERE / f"{PFX}_{n}.npz") for n in "AB"]
    H = [np.load(HOL / f"hol_{n}_final.npz") for n in "AB"]
    sets = list(map(str, Z[0]["names"]))
    sig = np.concatenate([z["sig"] for z in Z])
    D = {k: np.concatenate([h[k] for h in H]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    assert all(np.array_equal(z["tp"], h["tp"]) and np.array_equal(z["evt"], h["evt"]) for z, h in zip(Z, H))
    r = list(map(str, H[0]["rows"])).index("P2 pre-kink 0.08 at 8cm")
    res = np.concatenate([h["res"][:, :, r] for h in H])
    E = {}
    for c, pars in ((0, ("z0", "phi", "pt", "eta")), (1, ("d0",))):
        common = np.isfinite(res[:, c, 0]) & np.isfinite(sig[:, c, 0, 0])
        e = RP.errs(D, np.nan_to_num(res[:, c], nan=1.0))
        e = {t: np.where(common, v, np.nan) for t, v in e.items()}
        el = RP.with_lut(e, res[:, c], common, D["evt"])
        for t in pars:
            E[t] = (el[t], common, c)
    md, js = [], {}
    for t in ("pt", "z0", "phi", "eta", "d0"):
        e, common, c = E[t]
        for g in ("all", "barrel", "transition", "endcap"):
            md.append(f"\n### {t} [{K.UNIT[t]}], {g}\n\n| row | " + " | ".join(K.BINS) + " |\n|---|" + "---|" * 7)
            meas = [K.s68(e[RP.cell_mask(D, g, b) & common]) for b in range(7)]
            md.append("| fit + LUT (measured) | " + " | ".join(f"{v:.4g}" for v in meas) + " |")
            js[f"{t}|{g}|fit"] = meas
            for k, s in enumerate(sets):
                lim = [mix1s(sig[RP.cell_mask(D, g, b) & common, c, k, COL[t]] * SIGU[t], t) for b in range(7)]
                js[f"{t}|{g}|{s}"] = lim
                md.append(f"| {s} | " + " | ".join(f"{v:.4g}" for v in lim) + " |")
            for s in ("L4m", "L5", "L5s"):
                lim = js[f"{t}|{g}|{s}"]
                md.append(f"| fit / {s} | " + " | ".join(f"{a / b:.3f}" for a, b in zip(meas, lim)) + " |")
    Path(HERE / f"{PFX}sum.md").write_text("\n".join(md) + "\n")
    Path(HERE / f"{PFX}sum.json").write_text(json.dumps(js, indent=1))
    print("\n".join(md[:60]))


if __name__ == "__main__":
    main()
