"""verifier: parity re-run on a random sample (not the first N), raw and Lorentz hits; torch converged vs kf-holistic/fitlib wfit; 2-step vs converged in perigee AND report order; lin.py (free)"""
import json, sys
from pathlib import Path
import numpy as np, torch
import fitlib as FL, fits as FT, gfs, lin as L
torch.set_num_threads(8)
G = gfs.G
V = Path(__file__).resolve().parent
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
rng = np.random.default_rng(2026)
out = {}
gfs.set_ns(gfs.ns_all())
for name, beam in (("g17_0", True), ("g17_1", False)):
    for ver in ("hr", "hl"):
        ball, _ = gfs.load(name, ver)
        ix = np.sort(rng.choice(len(ball["h"]), N, replace=False))
        b = G.sub(ball, torch.tensor(ix))
        r2 = gfs.run_fit(b, beam)
        pc, Cc, _, _ = gfs.plain_n(b, beam, 20)
        sgc = G.sigmas(pc, Cc).numpy()
        parc = gfs.params(pc).numpy()
        ref_par, ref_sig = np.full((N, 5), np.nan), np.full((N, 5), np.nan)
        for i in range(N):
            n = int(b["mk"][i].sum())
            h = b["h"][i, :n].numpy()
            C = np.einsum("nij,nj,nkj->nik", b["U"][i, :n].numpy(), b["lam"][i, :n].numpy(), b["U"][i, :n].numpy()) - FT.EPS * np.eye(3)
            try:
                par, chi, ndf, sg = FL.wfit(h, C, FL.BS if beam else None)
                sg = sg.copy(); sg[1] /= 1e3
                ref_par[i], ref_sig[i] = par, sg
            except Exception:
                pass
        ok = np.isfinite(ref_par).all(1) & np.isfinite(sgc).all(1)
        # report-order estimate differences (d0 um, z0 mm, phi mrad, pT %, eta 1e-4); params order (c, eta, phi, d0, z0)
        def rep(pa):
            return np.stack([1e4 * pa[:, 3], 10 * pa[:, 4], 1e3 * pa[:, 2], 100 / np.abs(pa[:, 0]), 1e4 * pa[:, 1]], 1)
        A, B_ = rep(parc), rep(ref_par)
        dd = A - B_
        dd[:, 2] = 1e3 * ((parc[:, 2] - ref_par[:, 2] + np.pi) % (2 * np.pi) - np.pi)
        dd[:, 3] = 100 * (np.abs(ref_par[:, 0]) / np.abs(parc[:, 0]) - 1)
        o = dict(n=int(ok.sum()), ref_failed=int((~np.isfinite(ref_par).all(1)).sum()),
                 A_max_est_diff_in_ref_sigma=[float(np.max(np.abs(dd[ok, j]) / ref_sig[ok, j])) for j in range(5)],
                 A_max_rel_sigma_diff=[float(np.max(np.abs(sgc - ref_sig)[ok, j] / ref_sig[ok, j])) for j in range(5)])
        # C: 2 steps vs converged, perigee order (what parity.json has) and report order
        sdp = np.sqrt(np.diagonal(Cc.numpy(), axis1=1, axis2=2))
        dp = np.abs(r2["p"] - pc.numpy()) / sdp
        o["C_perigee_order_kappa_phi0_d_z0_tanl_p99_max"] = [[float(np.percentile(dp[ok, j], 99)), float(dp[ok, j].max())] for j in range(5)]
        A2 = rep(r2["par"]); d2 = A2 - A
        d2[:, 2] = 1e3 * ((r2["par"][:, 2] - parc[:, 2] + np.pi) % (2 * np.pi) - np.pi)
        d2[:, 3] = 100 * (np.abs(parc[:, 0]) / np.abs(r2["par"][:, 0]) - 1)
        dr = np.abs(d2) / sgc
        o["C_report_order_d0_z0_phi_pt_eta_p99_max"] = [[float(np.percentile(dr[ok, j], 99)), float(dr[ok, j].max())] for j in range(5)]
        o["C_max_rel_sigma_diff"] = [float(np.max(np.abs(r2["sig"] - sgc)[ok, j] / sgc[ok, j])) for j in range(5)]
        if not beam:
            ref = np.full((N, 5), np.nan)
            for i in range(N):
                n = int(b["mk"][i].sum())
                h = b["h"][i, :n].numpy()
                C = np.einsum("nij,nj,nkj->nik", b["U"][i, :n].numpy(), b["lam"][i, :n].numpy(), b["U"][i, :n].numpy()) - FT.EPS * np.eye(3)
                try:
                    ref[i] = L.fit_odr(h, C, L.seed(h), 2, False)
                except Exception:
                    pass
            okb = np.isfinite(ref).all(1)
            o["B_lin_max_diff_in_sigma"] = [float((np.abs(r2["p"] - ref)[okb, j] / sdp[okb, j]).max()) for j in range(5)]
            o["B_lin_failed"] = int((~okb).sum())
        out[f"{name}_{ver}"] = o
        print(name, ver, json.dumps(o), flush=True)
json.dump(out, open(V / "v2.json", "w"), indent=1)
