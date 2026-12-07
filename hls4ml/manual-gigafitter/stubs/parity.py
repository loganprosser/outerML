"""manual-gigafitter/stubs: parity of the torch gigafit on the stub hits with independent numpy references on the SAME raw stub hits (N random tracks of the whole gun17 sample, g17_0 = beam, g17_1 = free).
  A  converged torch weighted fit (many Gauss-Newton steps from the FastFit seed) vs kf-holistic's weighted fit without kinks and bend (fitlib.wfit: scipy Levenberg-Marquardt to convergence
     on the whitened 3D residuals, one arc length per hit, covariance (J^T J)^-1 marginalised over the arc lengths; beam mode with the beam line d = 0 +- 10 um): difference of the estimates in units of the
     reference's predicted sigma, and of the predicted sigmas (report units, relative)
  B  torch 2 Gauss-Newton steps (what the gigafitter uses) vs lin.py's numpy 'odr 2 steps' from lin.py's seed (free mode only: lin.py has no beam row): perigee difference in units of the fit's sigma
  C  torch 2 steps vs torch converged: how far 2 steps are from the converged fit (estimates / predicted sigma, predicted sigmas)
  D  conversion check: torch params(p) against fitlib.params(hits, p) on the same perigee
Covariance of a hit is rebuilt from the dumped axes: C = U diag(lam) U^T - EPS I."""
import json
import sys

import numpy as np
import torch

import fitlib as FL
import fits as FT
import gfs
import lin as L

torch.set_num_threads(4)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
G = gfs.G
SIG = ["d0 [um]", "z0 [mm]", "phi [mrad]", "pT [% of pT]", "eta [1e-4]"]
out = {}


def hits_cov(b, i):
    n = int(b["mk"][i].sum())
    h = b["h"][i, :n].numpy()
    U, lam = b["U"][i, :n].numpy(), b["lam"][i, :n].numpy()
    C = np.einsum("nij,nj,nkj->nik", U, lam, U) - FT.EPS * np.eye(3)
    return h, C


for name, beam in (("g17_0", True), ("g17_1", False)):
    gfs.set_ns(gfs.ns_all())
    b, meta = gfs.load(name, "hr")  # whole sample; N tracks drawn at random (the first N tracks are all gun17 sample A, 2 to 30 GeV)
    idx = np.sort(np.random.default_rng(1).choice(len(b["h"]), N, replace=False))
    b = G.sub(b, torch.tensor(idx))
    ptv = meta["pt"][idx]
    r2 = gfs.run_fit(b, beam)
    pc, Cc, _, _ = gfs.plain_n(b, beam, 12)
    sgc = G.sigmas(pc, Cc).numpy()
    pc = pc.numpy()
    ref_par, ref_sig, ref_p = [], [], []
    for i in range(N):
        h, C = hits_cov(b, i)
        try:
            par, chi, ndf, sg = FL.wfit(h, C, FL.BS if beam else None)
            ref_par.append(par)
            sg = sg.copy()
            sg[1] /= 1e3  # z0 um -> mm
            ref_sig.append(sg)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            ref_par.append(np.full(5, np.nan))
            ref_sig.append(np.full(5, np.nan))
    ref_par, ref_sig = np.array(ref_par), np.array(ref_sig)
    ok = np.isfinite(ref_par).all(1) & np.isfinite(sgc).all(1) & np.isfinite(pc).all(1)
    # A: estimates in report units (error difference) and predicted sigmas
    tp = gfs.params(torch.tensor(pc)).numpy()
    dpar = tp - ref_par
    dpar[:, 2] = (dpar[:, 2] + np.pi) % (2 * np.pi) - np.pi
    # report-unit differences: d0 um, z0 mm, phi mrad, pT %, eta 1e-4
    unit = np.array([1e4, 10, 1e3, 0, 1e4])
    cc = tp[:, 0]
    dd = dpar * unit
    dd[:, 3] = 100 * (np.abs(1 / cc) / np.abs(1 / ref_par[:, 0]) - 1)  # pT difference in % of pT
    dd[:, 0] = 1e4 * dpar[:, 3]
    dd[:, 1] = 10 * dpar[:, 4]
    dd[:, 2] = 1e3 * dpar[:, 2]
    dd[:, 4] = 1e4 * dpar[:, 1]
    rel = np.abs(sgc - ref_sig) / ref_sig
    A = dict(n_compared=int(ok.sum()), n_ref_failed=int((~np.isfinite(ref_par).all(1)).sum()),
             max_abs_estimate_diff={k: float(np.abs(dd[ok, j]).max()) for j, k in enumerate(["d0 [um]", "z0 [mm]", "phi [mrad]", "pT [% of pT]", "eta [1e-4]"])},
             max_estimate_diff_in_ref_sigma=[float((np.abs(dd[ok, j]) / ref_sig[ok, j]).max()) for j in range(5)],
             p99_estimate_diff_in_ref_sigma=[float(np.percentile(np.abs(dd[ok, j]) / ref_sig[ok, j], 99)) for j in range(5)],
             max_abs_sigma_diff={k: float(np.abs(sgc - ref_sig)[ok, j].max()) for j, k in enumerate(SIG)},
             max_rel_sigma_diff=[float(rel[ok, j].max()) for j in range(5)], median_rel_sigma_diff=[float(np.median(rel[ok, j])) for j in range(5)])
    # D: conversion
    pp = pc[ok][:200]
    hh = [hits_cov(b, i)[0] for i in np.flatnonzero(ok)[:200]]
    cd = np.array([np.abs(FL.params(h, q) - gfs.params(torch.tensor(q[None]))[0].numpy()) for h, q in zip(hh, pp)])
    cd[:, 2] = np.minimum(cd[:, 2], 2 * np.pi - cd[:, 2])
    D_ = dict(max_abs_diff_c_eta_phi_d0_z0=[float(x) for x in cd.max(0)])
    # C
    p2 = r2["p"]
    sg2 = r2["sig"]
    PER = ["kappa", "phi0", "d", "z0", "tanl"]  # order of p2, pc and Cc (perigee); NOT the report order d0, z0, phi, pT, eta
    sdc = np.sqrt(np.diagonal(Cc.numpy(), axis1=1, axis2=2))
    dpc = np.abs(p2 - pc) / sdc
    C_ = dict(parameter_order=PER, pT_range_GeV=[float(ptv.min()), float(ptv.max())], n_pT_ge_30=int((ptv >= 30).sum()), n_pT_ge_135=int((ptv >= 135).sum()),
              n_2step_off_gt_0p17_sigma=int((np.nanmax(dpc, 1) > 0.17).sum()), n_2step_off_gt_0p5_sigma=int((np.nanmax(dpc, 1) > 0.5).sum()),
              max_rel_sigma_diff=[float(np.nanmax(np.abs(sg2 - sgc)[ok, j] / sgc[ok, j])) for j in range(5)], median_rel_sigma_diff=[float(np.nanmedian(np.abs(sg2 - sgc)[ok, j] / sgc[ok, j])) for j in range(5)],
              p99_estimate_diff_in_sigma=[float(np.percentile(np.abs(p2 - pc)[ok, j] / (np.sqrt(np.diagonal(Cc.numpy(), axis1=1, axis2=2))[ok, j]), 99)) for j in range(5)],
              max_estimate_diff_in_sigma=[float((np.abs(p2 - pc)[ok, j] / (np.sqrt(np.diagonal(Cc.numpy(), axis1=1, axis2=2))[ok, j])).max()) for j in range(5)])
    res = dict(N=N, sample="random draw of N tracks of the whole gun17 sample (seed 1)", mode="beam" if beam else "free", A_converged_vs_kfholistic_wfit=A, C_2steps_vs_converged=C_, D_conversion=D_)
    if not beam:  # B: lin.py numpy 2 steps
        pb, ref = [], []
        for i in range(N):
            h, C = hits_cov(b, i)
            try:
                p0 = L.seed(h)
                ref.append(L.fit_odr(h, C, p0, 2, False))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                ref.append(np.full(5, np.nan))
        ref = np.array(ref)
        okb = np.isfinite(ref).all(1) & np.isfinite(p2).all(1)
        sd = np.sqrt(np.diagonal(Cc.numpy(), axis1=1, axis2=2))
        dif = np.abs(p2 - ref)[okb] / sd[okb]
        res["B_2steps_vs_lin_py"] = dict(n_compared=int(okb.sum()), n_lin_failed=int((~np.isfinite(ref).all(1)).sum()), max_diff_in_sigma=[float(x) for x in dif.max(0)],
                                         median_diff_in_sigma=[float(x) for x in np.median(dif, 0)], p99_diff_in_sigma=[float(np.percentile(dif[:, j], 99)) for j in range(5)])
    out[name] = res
    print(json.dumps(res, indent=1), flush=True)
json.dump(out, open(gfs.HERE / "parity.json", "w"), indent=1)
