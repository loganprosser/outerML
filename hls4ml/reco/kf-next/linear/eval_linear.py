"""eval_linear.py g17|pu [B=400]: trains the linear fits (beam: tr_0 non-holdout; free: w_1 non-holdout), predicts the test dump, adds rows through ES.prepare's hook, W/T/L.
LUT (ES.my_lut) fitted on the HOLDOUT muons of the training sample ((evt//7)%10==0, never trained on), not on test muons.  -> results_linear_{test}.json"""
import json, math, sys, time
import numpy as np
import evaluate_stubs as ES
import lin, lin2
HR = ES.HR
D = lin.D
CFG = {
    "linear, pure (stage 1 + 2 corrections)": (dict(wk=False, er=(1.0,), et=(), nst=2), 2),
    "linear, pure (stage 1 + 1 correction)": (dict(wk=False, er=(1.0,), et=(), nst=1), 1),
    "linear + weighted step (1 correction)": (dict(wk=False, er=(1.0,), et=(), nst=1, wls=1), 1),
    "linear + weighted step (2 corrections)": (dict(wk=False, er=(1.0,), et=(), nst=2, wls=1), 2),
}
REFS = ("improved KF + LUT", "kf-holistic final + test-fitted LUT", "gigafit + Lorentz + LUT", "official KF")
NH = 5.74  # mean stubs per track (kf-improve/stubstats.json, as cost_gf.py)


def dsp_of(name, ncorr, wls):
    """multiplications per track, counted as cost_gf.py / kf-improve cost.py: one Gauss-Newton linearisation = n*88 + 80 (+ n*11 arc length), DSP = ceil(mults*22/108)"""
    n = NH
    st1 = 7 * n + 5 * (3 * n + 1)            # rotation/ratio/radius per stub 7, 5 targets x (3 coords x n + 1) matvec
    res = 10 * n                              # reference helix residuals (t, dz): ~10 per stub
    mv = lambda nf: 5 * (nf + 1)
    gn = n * 88 + 80 + n * 11
    m = st1 + ncorr * (res + mv(2 * n + (5 if wls else 0)) + (gn if wls else 0))
    return dict(mults=round(m, 1), dsp=math.ceil(m * 22 / 108), stage1=round(st1, 1), per_correction=round(res + mv(2 * n + (5 if wls else 0)) + (gn if wls else 0), 1))


def main():
    test = sys.argv[1]; nb = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    t0 = time.time(); preds = {}
    for mode in ("beam", "free"):
        trn = lin.load("tr_0" if mode == "beam" else "w_1"); keep = (trn["evt"] // 7) % 10 != 0
        hold = {k: v[~keep] for k, v in trn.items()}
        sets = {"beam": ("g17_0", "pu_0"), "free": ("g17_1", "pu_1")}[mode]
        te = lin.load(sets[0 if test == "g17" else 1])
        for nm, (kw, nc) in CFG.items():
            m = lin2.Lin2(free=(mode == "free"), **kw).train(trn, keep)
            preds[(mode, nm)] = dict(test=m.predict(te), hold=m.predict(hold), hold_d={k: hold[k] for k in ("pt", "eta", "phi", "d0h", "z0h")}, nsec=m.nsec, nconst=m.nconst, unseen=m.unseen, te=te)
            print(mode, nm, "trained+predicted", round(time.time() - t0), "s", m.nsec, m.nconst, flush=True)
    res = dict(test=test, B=nb, cfg={k: dict(kw={a: str(b) for a, b in v[0].items()}) for k, v in CFG.items()})
    for mode in ("beam", "free"):
        c = 0 if mode == "beam" else 1
        def add(E, idx, pars, Dd):
            for nm in CFG:
                p = preds[(mode, nm)]
                P = np.stack([ES.take(p["test"][:, j], idx) for j in range(5)], 1)
                e = HR.errs(Dd, P)
                E[nm] = {t: (e[t] if t in pars else np.full(len(P), np.nan)) for t in HR.K.PAR}
                ok = np.isfinite(p["hold"]).all(1)
                Dh = {k: v[ok] for k, v in p["hold_d"].items()}
                E[nm + " + LUT"] = ES.my_lut(Dh, p["hold"][ok], Dd, P, pars)
        ctx = ES.prepare(test, mode, extra=add)
        sig = ES.sigma_tables(ctx)
        rows = [nm + s for nm in CFG for s in ("", " + LUT")]
        w = ES.wtl(ctx, rows, nb, refs=tuple(x for x in REFS if x in ctx["E"]))
        res[mode] = dict(notes=ctx["notes"], sigma={k: v for k, v in sig.items()}, wtl={k: dict(count=v["count"]) for k, v in w.items() if k.split(" vs ")[0] in rows},
                         info={nm: dict(nsec=preds[(mode, nm)]["nsec"], nconst=preds[(mode, nm)]["nconst"], unseen=preds[(mode, nm)]["unseen"]) for nm in CFG})
        print(mode, "common", ctx["notes"]["n_common"], round(time.time() - t0), "s", flush=True)
    res["dsp"] = {nm: dsp_of(nm, v[1], "wls" in v[0]) for nm, v in CFG.items()}
    json.dump(res, open(f"results_linear_{test}.json", "w"), default=float)


if __name__ == "__main__":
    main()
