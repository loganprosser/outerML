import sys, numpy as np, run_emulate as RE
J, sel = RE.jobs("test_disp")
rng = np.random.default_rng(1)
import run_fits as RF
for mode in ("keep", "code"):
    tot = {}
    for j in [J[i] for i in rng.choice(len(J), 2500, replace=False)]:
        P, Cv, S, M, _, low, ff = RF.prepare(j[:7])
        ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(j[0][s, k, 0, 0])]
        _, st = RE.options(P, Cv, ent, j[7], mode)
        for k, v in st.items(): tot[k] = tot.get(k, 0) + v
    print(mode, tot)
