import numpy as np, engine as E, runner as R
te = R.data("test_disp"); v = te["valid"]
np.set_printoptions(precision=4, suppress=True, linewidth=200)
for i in (0, 1, 2):
    n = te["n"][i]; p = te["p0"][i:i+1]
    P, js, J = E.geom(p, te["s0"][i:i+1]); r = (te["H"][i:i+1] - P)[0, :n]
    print("p0", p[0], "pt~", 0.0114/abs(p[0,0]))
    print("H", te["H"][i, :n].tolist()[:3]); print("P", P[0, :n].tolist()[:3]); print("s0", te["s0"][i, :n])
    print("|r|", np.linalg.norm(r, axis=1))
