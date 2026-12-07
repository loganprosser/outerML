"""nnbox post-hoc diagnostic (decided after the primary results, not declared): where does the B1 + net gain come from?  B1 + net on b_kf (5 B1 parameters only: a learned LUT)
and on b_cov (+ covariance, chi2, stub count, layer pattern; no per-stub residuals), 16x16, beam mode, runs_b1post_beam; vs B1 + LUT and vs B1 + net c 16x16 (same seed).
usage: eval_post.py TEST -> results_post_{TEST}.json"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import evaluate_stubs as ES
import eval_nb as EN

HR = ES.HR


def main():
    test = sys.argv[1]
    res = {}

    def add(E, idx, pars, D):
        NB = EN.D_of(EN.HERE / f"nb_{test}_c0.npz")
        ib = ES.lookup(D, NB["pt"], NB["eta"], NB["phi"], NB["evt"])[0]
        tk = lambda P: np.stack([ES.take(P[:, j], ib) for j in range(5)], 1)
        Tb = EN.D_of(EN.HERE / "nb_prompt_train.npz")
        E["B1 + LUT"] = ES.my_lut(Tb, Tb["B"][:, 1], D, tk(NB["B"][:, 1]), pars)
        for rdir, sets in ((EN.HERE / "runs_b1post_beam", ("b_kf", "b_cov")), (EN.HERE / "runs_b1_beam", ("c_cov_res",))):
            rows, info = EN.net_rows(NB, rdir, ("16x16",), sets, pars, test, "B1")
            res.setdefault("info", {}).update(info)
            for nm, P in rows.items():
                E[nm] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in HR.errs(D, tk(P)).items()}

    ctx = ES.prepare(test, "beam", extra=add)
    sig = ES.sigma_tables(ctx)
    pairs = []
    for sd in ("s42", "s1337", "s2024"):
        for s in ("b_kf", "b_cov"):
            pairs += [(f"B1 + net {s} 16x16 {sd}", "B1 + LUT"), (f"B1 + net c 16x16 {sd}", f"B1 + net {s} 16x16 {sd}")]
    ES._G["ctx"] = ctx
    ES.SEED = 7
    with Pool(int(os.environ.get("RI_PROCS", 14))) as p:
        got = p.map(ES.wtl_task, [(r, f, 400) for r, f in pairs], chunksize=1)
    w = {f"{r} vs {f}": dict(count=c, cells=cl) for (r, f), c, cl in got}
    res.update(wtl=w, wtl_param=ES.per_param(w, ctx["pars"]), sigma={k: v for k, v in sig.items() if k.startswith("B1")})
    for k, v in w.items():
        print(k, "{W}/{T}/{L}".format(**v["count"]), res["wtl_param"][k], flush=True)
    (EN.HERE / f"results_post_{test}.json").write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
