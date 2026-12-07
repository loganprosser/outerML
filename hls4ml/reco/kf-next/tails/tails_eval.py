"""kf-next/tails: 1 sigma tables + paired-bootstrap W/T/L of the heavy-tail / per-layer-scattering rows on gun17 (ES.prepare hook), each with and without the LUT (fitted on trn_tr3_{beam,free}.npz = non-holdout training muons).
usage: tails_eval.py [B=400]  -> results_tails.json, tables_tails.md   (needs res_test3.npz, trn_tr3_beam.npz, trn_tr3_free.npz)"""
import json
import sys
import numpy as np
import evaluate_stubs as ES
from pathlib import Path

HERE = Path(__file__).resolve().parent
HR = ES.HR
MINE = ["mix .2 x3", "t5 s.9", "lsc"]
FIN = "holistic final (unchanged, no LUT)"
FINL = "holistic final + LUT (train)"
REFS = (ES.IMPL, "kf-holistic final + test-fitted LUT", ES.G_ROWS[2], ES.OFF, FINL)
T = np.load(HERE / "res_test3.npz")
HOL = {n: np.load(ES.RECO / "kf-holistic" / f"hol_{n}_final.npz") for n in "AB"}
FINAL = "P2 pre-kink 0.08 at 8cm"


def extra_for(mode):
    c = 0 if mode == "beam" else 1
    tr = np.load(HERE / f"trn_tr3_{mode}.npz")
    trn_rows = list(tr["rows"])
    Dtr = {k: tr[k] for k in ("pt", "eta", "phi", "d0h", "z0h")}
    evt = T["evt"]
    Pfin = np.concatenate([HOL[n]["res"][:, c, list(HOL[n]["rows"]).index(FINAL)] for n in "AB"])

    def extra(E, idx, pars, D):
        ix, dup = ES.lookup(D, T["pt"], T["eta"], T["phi"], evt)
        mask = lambda e: {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in e.items()}
        for name, P_all, trname in [(FIN, Pfin, "final")] + [(m, T["res"][:, c, list(T["rows"]).index(m)], m) for m in MINE]:
            P = np.stack([ES.take(P_all[:, j], ix) for j in range(5)], 1)
            E[name if name != FIN else FIN] = mask(HR.errs(D, P))
            Ptr = tr["res"][:, c, trn_rows.index(trname)]
            E[(FINL if name == FIN else name + " + LUT")] = ES.my_lut(Dtr, Ptr, D, P, pars)
    return extra


def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    out, md = {}, []
    ROWS = [FIN, FINL] + MINE + [m + " + LUT" for m in MINE]
    for mode in ("beam", "free"):
        ctx = ES.prepare("g17", mode, extra=extra_for(mode))
        sig = ES.sigma_tables(ctx)
        w = ES.wtl(ctx, [r for r in ROWS], nb, refs=REFS)
        out[mode] = dict(n_common=ctx["notes"]["n_common"], notes=ctx["notes"], sigma={k: v for k, v in sig.items()}, wtl={k: v["count"] for k, v in w.items()},
                         wtl_param=ES.per_param(w, ctx["pars"]), cells={k: v["cells"] for k, v in w.items()})
        print(mode, ctx["notes"]["n_common"], flush=True)
        for k, v in w.items():
            print("  ", k, v["count"], flush=True)
    (HERE / "results_tails.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
