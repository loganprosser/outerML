"""Checks of wfeat_err.py (same environment as wfeat_err.py; run after it for the data-based part).
 1 frame: the canonical hits rebuilt from the job (mirror, repropagate, rotation) = X[:, 5:35]; W round trip through the perigee form; helix(q5, s) reproduces the hits
 2 residuals: pull * sigma = the stored plain residuals of wfeat.py (cols 81-104)
 3 one example by hand (track index EX of test_disp): independent re-derivation of d0_w2, d0_w3 (scipy least_squares), z0_w2, z0_w3 (explicit sums), the W covariance (Monte Carlo refit)
 4 pull widths: 1 sigma = (P84.13 - P15.87)/2 per hit slot and direction
 5 weighted vs classic inner fits and W-error calibration (reads data_recowe/test_disp.npz): spread of W error / predicted sigma for d0, z0
"""
import sys

import numpy as np
from scipy.optimize import least_squares

import fits as FT
import wfeat_err as WE

F3 = FT.F3
s68 = lambda v: float(np.diff(np.percentile(v, [15.87, 84.13]))[0] / 2)
N = 3000


def main():
    J = FT.jobs(["test_disp"])["test_disp"]
    d = np.load(FT.FC / "data_recowf" / "test_disp.npz")
    X = d["X"]
    G = [WE.geometry(J[i], X[i]) for i in range(N)]
    # 1 frame
    dh = []
    for i, g in enumerate(G):
        slots = g["slots"]
        dh.append(np.abs(g["h"] - X[i, 5:35].reshape(6, 5)[slots, :3]).max())
        q = F3.helix(g["q5"], g["s"])
    dh = np.array(dh)
    print(f"1 canonical hits vs X[:, 5:35]: max |diff| {dh.max():.2e} cm, P99 {np.percentile(dh, 99):.2e} cm (float32 storage)")
    rt = np.array([np.abs((F3.params(g["h"], *F3.from_perigee(g["q5"])) - g["p"]) * [1e3, 1e5, 1e5, 1e4, 1e4]).max() for g in G])
    print(f"  perigee round trip |params(from_perigee(to_perigee(W))) - W|, c 1e-3/GeV, eta/phi 1e-5, d0/z0 um: max {rt.max():.2e}, P99 {np.percentile(rt, 99):.2e}")
    rm = np.array([np.sqrt(np.mean(np.sum((g["h"][:, :2] - F3.helix(g["q5"], g["s"])[:, :2]) ** 2, 1))) * 1e4 for g in G])
    print(f"  rms xy distance hit - helix(W perigee, circle-projected s) per track [um]: median {np.median(rm):.0f}, P99 {np.percentile(rm, 99):.0f}")
    # 2 residuals
    a = []
    for i, g in enumerate(G):
        px, pz, sxy = WE.pulls(g)
        zres = pz * np.sqrt(g["V"][:, 2, 2])  # barrel hits only are compared (disk hits' second pull is a radial residual)
        sl = g["slots"]
        st = X[i, 81:105].reshape(6, 4)
        bar = np.abs(g["h"][:, 2]) < 120
        a.append([np.abs(1e4 * px * sxy - st[sl, 1]).max(), np.abs((1e4 * zres - st[sl, 2])[bar]).max() if bar.any() else 0.0])
    a = np.array(a)
    print(f"2 pull*sigma vs stored residuals (cols 81-104): max |diff| xy {a[:, 0].max():.3f} um, z {a[:, 1].max():.3f} um (float32 storage of the old columns)")
    # 3 hand example
    chi = X[:N, 79]
    EX = int(next(i for i in range(N) if len(G[i]["slots"]) == 6 and 0.8 < chi[i] < 1.2 and (np.abs(G[i]["h"][:, 2]) < 120).sum() >= 3 and (np.abs(G[i]["h"][:, 2]) >= 120).sum() >= 1))
    g = G[EX]
    n = len(g["slots"])
    print(f"\n3 example: test_disp row {EX}, {n} hits, W = {np.array2string(g['p'], precision=6)} [c, eta, phi, d0 cm, z0 cm]")
    np.set_printoptions(precision=6, suppress=True)
    px, pz, sxy = WE.pulls(g)
    print("  hit xyz [cm]:\n", g["h"], "\n  sigma along residual direction: xy [um]", np.round(1e4 * sxy, 1), " z [um]", np.round(1e4 * np.sqrt(g["V"][:, 2, 2]), 1))
    print("  pulls xy:", np.round(px, 3), " z:", np.round(pz, 3))
    f = WE.feats_e((J[EX], X[EX]))[0]
    print("  d0_w2, d0_w3, z0_w2, z0_w3 [um rel. W] (code):", np.round(f[:4], 2), " classic d0_in2R, d0_in3, z0_in2, z0_in1:", np.round(X[EX, 105:109], 2))
    # independent: d0_w2 by scipy on the weighted problem, parameters (|C|), fixed R and direction
    Cc, R, sign = g["Cc"], g["R"], g["sign"]
    c0 = np.linalg.norm(Cc)
    uc = Cc / c0
    w = 1 / sxy ** 2
    r2 = least_squares(lambda c: np.sqrt(w[:2]) * (np.hypot(*(g["h"][:2, :2] - c[0] * uc).T) - R), [c0], xtol=1e-14, ftol=1e-14)
    r3 = least_squares(lambda c: np.sqrt(w[:3]) * (np.hypot(*(g["h"][:3, :2] - c[0] * uc).T) - R), [c0], xtol=1e-14, ftol=1e-14)
    print("  d0_w2 scipy:", round(1e4 * -sign * (r2.x[0] - c0), 2), " d0_w3 scipy:", round(1e4 * -sign * (r3.x[0] - c0), 2))
    # z0 explicit
    k, f0 = g["q5"][:2]
    zs = []
    for m in (2, 3):
        num = den = 0.0
        for i in range(m):
            t = np.array([np.cos(f0 + k * g["s"][i]), np.sin(f0 + k * g["s"][i])])
            e = np.array([-g["tanl"] * t[0], -g["tanl"] * t[1], 1.0])
            var = sum(e[a_] * g["V"][i][a_, b_] * e[b_] for a_ in range(3) for b_ in range(3))
            q = g["h"][i, 2] - g["tanl"] * g["s"][i]
            num += q / var
            den += 1 / var
            if m == 2:
                print(f"    hit {i}: q = z - tanl s = {q:.6f} cm, sigma_q = {1e4 * np.sqrt(var):.1f} um, W z0 = {g['p'][4]:.6f} cm")
        zs.append(1e4 * (num / den - g["p"][4]))
    print("  z0_w2, z0_w3 explicit:", np.round(zs, 2))
    # covariance by Monte Carlo refit of the whole W model
    sig, corr = WE.w_covariance(g)
    print("  W sigma from (J^T J)^-1  [c rel, eta 1e-4, phi urad, d0 um, z0 um]:", np.round(sig * [1, 1e4, 1e6, 1e4, 1e4], 4))
    rng = np.random.default_rng(1)
    q_true = np.r_[g["q5"], g["s"]]
    mean = F3.helix(q_true[:5], q_true[5:])
    Lc = np.linalg.cholesky(g["V"])
    fits = []
    for _ in range(400):
        hh = mean + np.einsum("nij,nj->ni", Lc, rng.normal(size=(n, 3)))
        res = lambda q: np.einsum("nij,nj->ni", g["whit"], hh - F3.helix(q[:5], q[5:])).ravel()
        sc = np.r_[1e-4, 1e-3, 1e-3, 1e-3, 1e-3, np.full(n, 1.0)]
        qq = least_squares(res, q_true, method="lm", x_scale=sc, xtol=1e-12, ftol=1e-12).x
        fits.append(F3.params(hh, *F3.from_perigee(qq[:5])))
    fits = np.array(fits)
    fits[:, 2] = (fits[:, 2] - fits[:, 2].mean() + np.pi) % (2 * np.pi) - np.pi
    mc = np.r_[fits[:, 0].std() / abs(g["p"][0]), 1e4 * fits[:, 1].std(), 1e6 * fits[:, 2].std(), 1e4 * fits[:, 3].std(), 1e4 * fits[:, 4].std()]
    print("  Monte Carlo (400 refits of simulated hits, same V):                          ", np.round(mc, 4))
    print("  correlations code d0-z0 / c-d0 / c-phi:", round(corr[3, 4], 3), round(corr[0, 3], 3), round(corr[0, 2], 3), " MC:",
          round(np.corrcoef(fits[:, 3], fits[:, 4])[0, 1], 3), round(np.corrcoef(fits[:, 0], fits[:, 3])[0, 1], 3), round(np.corrcoef(fits[:, 0], fits[:, 2])[0, 1], 3))
    # 4 pull widths
    PX, PZ, B = [], [], []
    for g in G:
        px, pz, _ = WE.pulls(g)
        for i, k in enumerate(g["slots"]):
            PX.append((k, px[i], abs(g["h"][i, 2]) < 120)), PZ.append((k, pz[i], abs(g["h"][i, 2]) < 120))
    print("\n4 pull 1 sigma (P84.13 - P15.87)/2 and median, per slot (barrel hits | disk hits):")
    for k in range(6):
        row = []
        for nm, P in (("xy", PX), ("z", PZ)):
            for bar in (True, False):
                v = np.array([p for kk, p, b in P if kk == k and b == bar])
                row.append(f"{nm} {'barrel' if bar else 'disk'}: {s68(v):.2f} (med {np.median(v):+.2f}, n={len(v)})" if len(v) > 50 else f"{nm} {'barrel' if bar else 'disk'}: n={len(v)}")
        print(f"  slot {k}: " + "; ".join(row))
    # 4b one Gauss-Newton iteration (what an FPGA would do) vs the 3 used for the features
    a1 = np.array([WE.d0_weighted(g, 1) - WE.d0_weighted(g, 4) for g in G])
    print(f"\n4b d0_w2, d0_w3 with 1 instead of 4 Gauss-Newton iterations: rms diff {np.sqrt((a1 ** 2).mean(0)).round(2)} um, P99 |diff| {np.percentile(np.abs(a1), 99, axis=0).round(2)} um; "
          f"feature rms {np.sqrt(np.mean([WE.d0_weighted(g, 1) ** 2 for g in G], 0)).round(0)} um")
    # 5 W error calibration on the data columns
    p = "data_recowe"
    try:
        E = np.load(FT.FC / p / "test_disp.npz")
    except FileNotFoundError:
        return
    Xe = E["X"]
    sd0, sz0 = 10 ** Xe[:, 128], 10 ** Xe[:, 129]
    e0, ez = 1e4 * (Xe[:, 3] - E["d0"]), 1e4 * (Xe[:, 4] - E["z0"])
    pt = E["pt"]
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    print("\n5a Spearman rank correlation, error-aware vs classic inner fit (test_disp):", {n: round(float(np.corrcoef(rk(Xe[:, a_]), rk(Xe[:, b_]))[0, 1]), 3) for n, a_, b_ in
          (("d0_w2 / d0_in2R", 109, 105), ("d0_w3 / d0_in3", 110, 106), ("z0_w2 / z0_in2", 111, 107), ("z0_w3 / z0_in1", 112, 108))})
    print("  1 sigma of each inner-fit column minus the W error it should predict: error of (W + feature) [um], W alone:")
    for n, a_, tgt, trg in (("d0_in2R", 105, "d0", 1e4 * E["d0"]), ("d0_w2", 109, "d0", 1e4 * E["d0"]), ("d0_in3", 106, "d0", 1e4 * E["d0"]), ("d0_w3", 110, "d0", 1e4 * E["d0"]),
                            ("z0_in2", 107, "z0", 1e4 * E["z0"]), ("z0_w2", 111, "z0", 1e4 * E["z0"]), ("z0_in1", 108, "z0", 1e4 * E["z0"]), ("z0_w3", 112, "z0", 1e4 * E["z0"])):
        w = 1e4 * Xe[:, 3 if tgt == "d0" else 4]
        print(f"   {n:8s} alone as estimator (W + feature - truth): 1 sigma {s68(w + Xe[:, a_] - trg):.0f} um   (W alone {s68(w - trg):.0f} um)")
    print("\n5 W error / predicted sigma (all 12126 test_disp tracks; sigma from the covariance, no scattering): 1 sigma by pT bin")
    for lo, hi in ((0, 5), (5, 10), (10, 30), (30, 100), (100, 1e9)):
        m = (pt >= lo) & (pt < hi)
        print(f"  pT {lo}-{hi} GeV: n={m.sum()}  d0 error/sigma {s68(e0[m] / sd0[m]):.2f}  z0 error/sigma {s68(ez[m] / sz0[m]):.2f}   median predicted sigma d0 {np.median(sd0[m]):.0f} um, z0 {np.median(sz0[m]):.0f} um; measured 1 sigma d0 {s68(e0[m]):.0f} um, z0 {s68(ez[m]):.0f} um")


if __name__ == "__main__":
    main()
