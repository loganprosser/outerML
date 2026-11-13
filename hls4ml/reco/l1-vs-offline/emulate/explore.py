"""Checks of the stub construction on real clusters (no fits): module pairing, sensor normal, bend distribution, window pass rate."""
import sys
import numpy as np
import run_emulate as RE
import run_fits as RF
import stubs_lib as SL

J, sel = RE.jobs("test_disp")
rng = np.random.default_rng(0)
cos, bend, win, sep, ps_l, mism, inw, resid = [], [], [], [], [], 0, [], []
for j in [J[i] for i in rng.choice(len(J), 1500, replace=False)]:
    P, Cv, S, M, _, low, ff = RF.prepare(j[:7])
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(j[0][s, k, 0, 0])]
    idx = {e: i for i, e in enumerate(ent)}
    for k in range(6):
        if (0, k) in idx and (1, k) in idx:
            lo, up = idx[(0, k)], idx[(1, k)]
            g = j[7]
            if g[0, k, 0, 0] >> 2 != g[1, k, 0, 0] >> 2:
                mism += 1
                continue
            Pl, Q, C = P[lo][0], P[up][0], Cv[lo][0]
            n, u, v = SL.axes(C)
            d = Q - Pl
            cos.append(abs(d @ n) / np.linalg.norm(d))
            s = SL.stub(Pl, C, Q, g[0, k, 0], "half")
            sc = SL.stub(Pl, C, Q, g[0, k, 0], "code")
            sep.append(abs(d @ n))
            ps_l.append(s["ps"])
            bend.append(s["bend"]), win.append(s["window"]), inw.append(sc["in_window"])
            resid.append(((Q - s["pseudo"]) @ u / s["hs"], (Q - s["pseudo"]) @ v, (Q - s["pseudo"]) @ n))
cos, bend, win, sep, ps_l, inw, resid = map(np.array, (cos, bend, win, sep, ps_l, inw, resid))
print("pairs", len(cos), "stack mismatch", mism)
print("|cos(Q-P, n)| quantiles 1,5,50:", np.percentile(cos, [1, 5, 50]))
print("separation along n [mm] PS / 2S quantiles 5,50,95:", np.percentile(sep[ps_l] * 10, [5, 50, 95]), np.percentile(sep[~ps_l] * 10, [5, 50, 95]))
print("bend (half-strips) quantiles 1,16,50,84,99 PS:", np.percentile(bend[ps_l], [1, 16, 50, 84, 99]), "2S:", np.percentile(bend[~ps_l], [1, 16, 50, 84, 99]))
print("window half-strips min/max", win.min(), win.max(), " in window:", inw.mean(), "(PS", inw[ps_l].mean(), "2S", inw[~ps_l].mean(), ")")
pp=ps_l
print("PS only v residual rms um", np.sqrt((resid[pp,1]**2).mean())*1e4, "median abs", np.median(np.abs(resid[pp,1]))*1e4)
print("pseudo-hit residual vs upper cluster (u in half-strips, v um, n um) rms:", np.sqrt((resid ** 2).mean(0)) * [1, 1e4, 1e4])
print("u residual quantiles (half-strips) 16,50,84", np.percentile(resid[:, 0], [16, 50, 84]))
