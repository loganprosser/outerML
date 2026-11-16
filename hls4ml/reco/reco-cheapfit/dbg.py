import numpy as np, engine as E, modules as M, kgain as KG, hybrid as HY, runner as R, time
tr, te = R.data("train_disp"), R.data("test_disp")
d = R.truth("test_disp")
def rep(p, tag):
    par = E.to_params(p, te["H"], te["valid"]); e = R.errors(par, te["ff"], d)
    print(tag, {t: round(R.EV.s68(e[t]), 3) for t in ("d0", "phi", "pt", "eta")}, flush=True)
for form in ("hits", "stub"):
    X, Y = (M.hit_slots(tr), M.hit_slots(te)) if form == "hits" else (M.modules(tr, "stub"), M.modules(te, "stub"))
    pf, _ = E.fit(Y["H"], Y["W"], Y["valid"], Y["p0"], Y["s0"], 2, True); rep(pf, form + " GN 2 + removal")
    for ew, npt, ut in ((0.2, 1, False), (0.2, 4, False), (0.1, 8, True)):
        h = HY.Hyb(X, ew, npt, ut)
        for ps in (1, 2):
            p, miss = HY.apply(h, Y, ps, True); rep(p, f"{form} hybrid eta {ew} pt {npt} type {ut} passes {ps} entries {h.entries} miss {miss.sum()}")
