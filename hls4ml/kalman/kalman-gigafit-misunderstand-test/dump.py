"""manual-gigafitter: the improved KF (kf-nn K4c) of every muon frozen as arrays, so gf.py can run the whole chain hits -> fit 1 -> fit 2 in torch.
Per track, at the W-fit reference helix q (perigee kappa, phi0, d, z0, tanl):
  per step i (stub, radial order, < NS) and measurement k (0 lower hit, 1 bend pseudo-hit):
    m [2], H [2,5] (kfimp.build_steps), P [2,2] = module axes (x, v) in the measurement plane, var [2] = stated variance along x, v;  R = P diag(var) P^T + BSF I
    f1 = stub features for NN1 (FEAT1)
  kinks: G [NS,5,2], th2 [NS] (Highland width^2 at the pass-1 pT, kink after step i), Gpre, th2pre
  x_kf = improved KF output - q, J [5,5] = d(errors in report units d0 um, z0 mm, phi mrad, pT %, eta 1e-4)/d(perigee), e_kf (errors of the improved KF), s_kf (its predicted 1 sigma), pattern, truth.
  dump.py OUT.npz gun17 COLL [limit=N] | dump.py OUT.npz prep COLL F1.npz,F2.npz [limit=N]      (run.sh; RI_PROCS processes)"""
import os
import sys
from multiprocessing import Pool

import numpy as np

import feat as F  # kf-nn: module table T, kf_oi, pattern, PRE, and K (common), FL (fitlib), M (kfimp)
import run_feat as RF

K, FL, M, T, PRE = F.K, F.FL, F.M, F.T, F.PRE
NS, BSF, SIGB = 8, 2.5e-7, 1e-3
FEAT1 = ("r", "z", "barrel", "ps", "layer", "bend_hit", "xr", "xphi", "xz", "vr", "vphi", "vz", "nr", "nphi", "nz",
         "bendFE", "bendOff", "window", "sep", "shift_x_um", "log_var_u", "log_var_v")


def errs(j, p):
    """kf-holistic report.errs for one track: p = (c, eta, phi, d0, z0)"""
    c, eta, phi, d0, z0 = p
    return np.array([1e4 * (d0 + j["d0h"]), 10 * (z0 - j["z0h"]), 1e3 * F.wrap(phi - j["phi"]), 100 * (1 / abs(c) / j["pt"] - 1), 1e4 * (eta - j["eta"])])


def frames(Hh, Ch, si, q):
    """measurement frame Q [3,2] of every hit, as kfimp.build_steps"""
    out = []
    for j in range(len(Hh)):
        s = M.find_s(q, Hh[j], np.linalg.inv(Ch[j] + BSF * np.eye(3)))
        t = M.tang(q, s)
        t = t / np.linalg.norm(t)
        e1 = np.cross(t, [0.0, 0.0, 1.0])
        if np.linalg.norm(e1) < 1e-3:
            e1 = np.cross(t, [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        out.append(np.stack([e1, np.cross(t, e1)], 1))
    return out


def track(j, coll):
    off = j["off"].get(coll)
    if off is None:
        return None
    beam = coll == 0
    S0 = off["stubs"]
    if not 3 <= len(S0) <= NS or any(s["detId"] not in T for s in S0):
        return None
    S = sorted(S0, key=lambda d: np.linalg.norm(d["Pin"]))  # = assemble's order
    try:
        Hr, Cr, Rr, si, ps_ = K.assemble(S, T, lorentz=True, bend=True)
        q = FL._w(Hr, Cr, FL.BS if beam else None)[0].x[:5]
        steps = M.build_steps(Hr, Cr, Rr, si, ps_, q, scat_unc=0.0)
        qf, _ = M.run_kf(steps, q, beam, mode="filter", pn=True, ms=1.0, pre=None)
        qo, Cov = F.kf_oi(steps, q, beam, qf)[:2]
        Q = frames(Hr, Cr, si, q)
        n = len(steps)
        o = dict(m=np.zeros((NS, 2, 2)), H=np.zeros((NS, 2, 2, 5)), P=np.zeros((NS, 2, 2, 2)), var=np.ones((NS, 2, 2)), mk=np.zeros((NS, 2)), f1=np.zeros((NS, 2, len(FEAT1))),
                 G=np.zeros((NS, 5, 2)), th2=np.zeros(NS))
        hit = 0
        for i in range(n):
            st = S[i]
            t = T[st["detId"]]
            lay = K.decode(st["detId"], t["barrel"])[1]
            for k, (m, Hm, R) in enumerate(steps[i]["meas"]):
                A = np.stack([t["x"], t["v"]], 1)
                Ap = np.linalg.pinv(A)
                var = np.diag(Ap @ Cr[hit] @ Ap.T)
                assert np.allclose(A @ np.diag(var) @ A.T, Cr[hit], atol=1e-12)
                P = Q[hit].T @ A
                assert np.allclose(P @ np.diag(var) @ P.T + BSF * np.eye(2), R, rtol=1e-9, atol=1e-15)
                p3 = Hr[hit]
                rr = np.hypot(p3[0], p3[1])
                er, ephi = np.array([p3[0], p3[1], 0.0]) / rr, np.array([-p3[1], p3[0], 0.0]) / rr
                cyl = lambda u: [u @ er, u @ ephi, u[2]]
                o["m"][i, k], o["H"][i, k], o["P"][i, k], o["var"][i, k], o["mk"][i, k] = m, Hm, P, var, 1.0
                o["f1"][i, k] = [rr, p3[2], t["barrel"], t["ps"], lay, k, *cyl(t["x"]), *cyl(t["v"]), *cyl(t["n"]), st["bendFE"], st["bendOff"], t["w"], t["sep"],
                                 1e4 * (t["shift"] @ t["x"]), np.log(var[0]), np.log(var[1])]
                hit += 1
            if i < n - 1:
                o["G"][i] = M.kink_G(q, steps[i]["s"])
                o["th2"][i] = M.theta_of(steps[i], qf, 1.0) ** 2
        xx = PRE[0] * np.sqrt(1 + qf[4] ** 2)
        ptot = 0.3 * 3.8 / (100 * max(abs(qf[0]), 1e-7)) * np.sqrt(1 + qf[4] ** 2)
        o["Gpre"] = M.kink_G(q, PRE[1])
        o["th2pre"] = (0.0136 / ptot * np.sqrt(xx) * (1 + 0.038 * np.log(xx))) ** 2
        J = np.zeros((5, 5))  # d(report errors)/dq at qo: rows d0, z0, phi, pt, eta
        for a, (e, h) in enumerate(zip(np.eye(5), FL.STEP5)):
            dp = FL.dparams(Hr, qo, e, h)  # d(c, eta, phi, d0, z0)/dq_a
            c = FL.params(Hr, qo)[0]
            J[:, a] = [1e4 * dp[3], 10 * dp[4], 1e3 * dp[2], -100 * dp[0] / (c * abs(c) * j["pt"]), 1e4 * dp[1]]
        sg = FL.sigma(Hr, qo, Cov)
        sg[1] /= 1e3  # z0 um -> mm
        o.update(qref=q, x_kf=qo - q, cov_kf=Cov, J=J, e_kf=errs(j, FL.params(Hr, qo)), s_kf=sg, p_kf=FL.params(Hr, qo), n=n,
                 pattern=F.pattern(S), rot=-np.arctan2(Hr[0, 1], Hr[0, 0]))
        return o
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError):
        return None


def one(a):
    return track(*a)


def main():
    a = sys.argv[1:]
    kw = dict(x.split("=") for x in a if "=" in x)
    pos = [x for x in a if "=" not in x]
    out, src, coll = pos[0], pos[1], int(pos[2])
    jobs = RF.jobs_gun17() if src == "gun17" else RF.jobs_prep(pos[3].split(","), [coll], True)
    jobs = [j for j in jobs if coll in j["off"]][: int(kw["limit"]) if "limit" in kw else None]
    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        res = p.map(one, [(j, coll) for j in jobs], chunksize=64)
    ok = np.array([r is not None for r in res])
    print(src, coll, "tracks", len(jobs), "dumped", int(ok.sum()), flush=True)
    keep = [r for r in res if r is not None]
    D = {k: np.stack([r[k] for r in keep]) for k in keep[0]}
    jk = [j for j, r in zip(jobs, res) if r is not None]
    for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h", "samp"):
        D[k] = np.array([j[k] for j in jk])
    D["n_tracks"] = len(jobs)
    np.savez_compressed(out, **D)


if __name__ == "__main__":
    main()
