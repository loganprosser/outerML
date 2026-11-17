"""kf-improve rows: python port of the official KF (rows P*) and our Kalman-filter variants (rows K*, X*) on the official final stub sets of gun17.
Output imp_{A,B}_{set}[_part][_test].npz in the format of kf-holistic hol_*.npz (res [N, 2 coll, rows, 5 FastFit params c, eta, phi, d0, z0]) + port [N,2,nport,7] (qpt, phi0, z0, tanl, d0, chi2rphi, chi2rz).
Usage (cluster, run.sh): run_rows.py SAMPLE[,SAMPLE] SET [all|even|odd] [limit]   env RI_PROCS (<= 24)"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import kfimp as M

HERE = Path(__file__).resolve().parent
G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
T = pickle.load(open(HERE.parent / "kf-holistic" / "modtab.pkl", "rb"))


def S(qsrc=None, ocov=None, lor=0, bend=0, scat=0, pn=0, mode="filter", ms=1.0, pre=None, ptq="state", sigb=1e-3, psc=1.0, oi_from=None, disk=1.0):
    return dict(qsrc=qsrc, ocov=ocov, lor=lor, bend=bend, scat=scat, pn=pn, mode=mode, ms=ms, pre=pre, ptq=ptq, sigb=sigb, psc=psc, oi_from=oi_from, disk=disk)


PRE = (0.08, 8.0)
ROWSETS = {
    "main": {
        "K0 default info": S(scat=1),
        "K1 +Lorentz": S(lor=1, scat=1),
        "K2 +bend": S(lor=1, bend=1, scat=1),
        "K3a +process noise, filter only": S(lor=1, bend=1, pn=1),
        "K3b +process noise, RTS smoother": S(lor=1, bend=1, pn=1, mode="rts"),
        "K3c +process noise, outside-in refit": S(lor=1, bend=1, pn=1, mode="oi", oi_from="K3a +process noise, filter only"),
        "K4 +material before first stub (RTS)": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE),
        "K4c material before first stub (outside-in)": S(lor=1, bend=1, pn=1, mode="oi", pre=PRE, oi_from="K3a +process noise, filter only"),
    },
    "portonly": {},
    "seedoff": {
        "S0 K4 linearised at the official KF output": S(qsrc="off", lor=1, bend=1, pn=1, mode="rts", pre=PRE),
        "S1 K0 default info linearised at the official KF output": S(qsrc="off", scat=1),
        "S2 K4 linearised at the official output, 1 iteration of re-linearisation at the K4 result": S(qsrc="off2", lor=1, bend=1, pn=1, mode="rts", pre=PRE),
    },
    "cov": {
        "K0 default info": S(scat=1),
        "Z0 official-style stub covariance (phi,z diagonal) everywhere": S(scat=1, ocov="all"),
        "Z1 official-style covariance for tilted barrel modules only": S(scat=1, ocov="tilt"),
        "Z2 official-style covariance for disk modules only": S(scat=1, ocov="disk"),
    },
    "extra2": {
        "K4 +material before first stub (RTS)": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE),
        "X4b K4 seed prior variance x100": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE, psc=100.0),
        "X4c K4 seed prior variance x0.01": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE, psc=0.01),
        "X4d K4 seed prior variance x1e4": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE, psc=1e4),
    },
    "extra": {
        "K4 +material before first stub (RTS)": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE),
        "X1 K4 scattering scale 0.5": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE, ms=0.5),
        "X2 K4 scattering scale 2": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE, ms=2.0),
        "X3 K4 with fixed seed pT in Q": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE, ptq="seed"),
        "X4 K4 seed prior 100x wider (variance)": S(lor=1, bend=1, pn=1, mode="rts", pre=PRE, psc=100.0),
        "X5 K4 no bend": S(lor=1, bend=0, pn=1, mode="rts", pre=PRE),
        "X6 K3b no material before first stub, official unc. term kept": S(lor=1, bend=1, pn=1, scat=1, mode="rts"),
    },
}
PORT = ["P0 port seed=reference fit", "P1 port seed=official output", "P2 port seed=reference fit, no HO terms", "P3 port seed=reference, alpha sign flipped", "P4 port with exact projected stub covariance (sparse H)"]


def ff(Hh, q):
    return FL.params(Hh, q)


def one(job):
    rows = ROWS
    res = np.full((2, len(rows), 5), np.nan)
    port = np.full((2, len(PORT), 7), np.nan)
    qref = np.full((2, 5), np.nan)
    nst = np.zeros(2, int)
    for c in (0, 1):
        if c not in job["off"]:
            continue
        St = job["off"][c]["stubs"]
        nst[c] = len(St)
        if len(St) < 3:
            continue
        try:
            Hr, Cr, Rr, si_r, ps_r = K.assemble(St, T, lorentz=True, bend=True)
            w, _, _ = FL._w(Hr, Cr, FL.BS if c == 0 else None)
            q = w.x[:5]
            qref[c] = q
            ptseed = 0.3 * 3.8 / (100 * abs(q[0]))
            # ---- port of the official KF
            G = M.stub_geo(St, T)
            o = job["off"][c]
            sd = (-q[0] / M.IPR, q[1], q[3], q[4], q[2])  # (q/pT, phi0, z0, tanL, d0) from the reference fit
            sd_off = (-np.sign(q[0]) / o["pt"], o["phi"], o["z0"], np.sinh(o["eta"]), o["d0"])
            npar = 4 if c == 0 else 5
            port[c, 0] = M.official_kf(G, sd, npar)
            port[c, 1] = M.official_kf(G, sd_off, npar)
            port[c, 2] = M.official_kf(G, sd, npar, ho=False)
            port[c, 3] = M.official_kf(M.stub_geo(St, T, -1.0), sd, npar)
            port[c, 4] = M.official_kf(G, sd, npar, exact_cov=True)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
        done = {}
        for r, (name, sp) in enumerate(rows.items()):
            try:
                Hh, Ch, Rh, si, isps = K.assemble(St, T, lorentz=bool(sp["lor"]), bend=bool(sp["bend"]), rd=sp["disk"])
                qq = q
                if sp["qsrc"]:
                    qq = np.array([np.sign(q[0]) * 0.3 * 3.8 / (100 * o["pt"]), o["phi"], (o["d0"] if c == 1 else 0.0), o["z0"], np.sinh(o["eta"])])  # perigee params of the official output
                if sp["ocov"]:
                    Ch = M.official_cov(Hh, Ch, isps, St, T, q, sp["ocov"])
                steps = M.build_steps(Hh, Ch, Rh, si, isps, qq, scat_unc=(0.00075 / ptseed) ** 2 if sp["scat"] else 0.0)
                qf = done[sp["oi_from"]] if sp["oi_from"] in done else None
                qo, _ = M.run_kf(steps, qq, c == 0, mode=sp["mode"], pn=bool(sp["pn"]), ms=sp["ms"], pre=sp["pre"], pt_q=sp["ptq"] if qf is None else "fix", q_fix=qf if sp["ptq"] != "seed" else qq,
                                 sig_beam=sp["sigb"], prior_scale=sp["psc"])
                if sp["qsrc"] == "off2":  # re-linearise once at the first result
                    steps = M.build_steps(Hh, Ch, Rh, si, isps, qo, scat_unc=0.0)
                    qo, _ = M.run_kf(steps, qo, c == 0, mode=sp["mode"], pn=bool(sp["pn"]), ms=sp["ms"], pre=sp["pre"], pt_q="state", sig_beam=sp["sigb"], prior_scale=sp["psc"])
                done[name] = qo
                res[c, r] = ff(Hh, qo)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
                pass
    return res, port, qref, nst


def main(name, setname, part="all", limit=None):
    global ROWS
    ROWS = ROWSETS[setname]
    jobs = pickle.load(open(G17 / f"jobs_{name}.pkl", "rb"))
    if part != "all":
        jobs = [j for j in jobs if j["evt"] % 2 == (0 if part == "even" else 1)]
    jobs = jobs[:limit]
    with Pool(min(int(os.environ.get("RI_PROCS", 24)), 24)) as p:
        out = p.map(one, jobs, chunksize=8)
    res, port, qref, nst = (np.array([o[i] for o in out]) for i in range(4))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    off = {f"off{c}_{k}": np.array([j["off"][c][k] if c in j["off"] else np.nan for j in jobs]) for c in (0, 1) for k in ("pt", "eta", "phi", "z0", "d0", "chi2red", "nstub")}
    tag = f"{setname}" + ("" if part == "all" else f"_{part}") + ("_test" if limit else "")
    np.savez_compressed(HERE / f"imp_{name}_{tag}.npz", res=res, port=port, qref=qref, drop=np.full(res.shape[:3], -2), nh=np.zeros(res.shape[:3], int), nst=nst, rows=np.array(list(ROWS)), portrows=np.array(PORT), **meta, **off)
    print(name, setname, part, len(jobs), "done; NaN fraction per row (beam):", dict(zip(ROWS, np.isnan(res[:, 0, :, 0]).mean(0).round(4))), "(free):", np.isnan(res[:, 1, :, 0]).mean(0).round(4), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    lim = int(a[-1]) if a[-1].isdigit() else None
    a = a[:-1] if lim else a
    for n in a[0].split(","):
        main(n, a[1], a[2] if len(a) > 2 else "all", lim)
