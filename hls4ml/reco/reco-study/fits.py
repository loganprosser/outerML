"""Classical fits on the reco hits that use what FastFit ignores, for every row of the reco FPGA datasets (fpga-config/data_reco):
  W : the maximum-likelihood helix for Gaussian hit errors: 5 helix parameters + one arc length per hit, each hit's 3D residual
      whitened with its own error matrix (ph2_xx..zx, + (5 um)^2 so the plane constraint stays finite). No scattering.
  G : W + two scattering angles at every hit but the last (direction kinks, curvature kept), each with a Gaussian prior of width
      theta0: Highland with x/X0 = ph2_radL x path length, p from W, theta0^2 scaled by MAT (one knob, tuned on the holdout).
      A broken-lines fit: equivalent to a linear Kalman filter + smoother, without energy loss.
New columns, appended to a copy of each npz in fpga-config/data_recofit (63..80):
  63-67 W - FastFit and 68-72 G - FastFit, in train.py's target units (d0, z0 um; phi urad; pt: 100 (|c/c_FastFit| - 1); eta 1e-4)
  73-78 per hit slot log10(long axis of the error ellipse / um) (0 = no hit): which coordinate is coarse (PS ~400 um, 2S 1.4 cm)
  79-80 W and G chi2 / ndf
Same hits as fpga-config/data.py (mirror, then the leak-free displacement of hits-signal/data.py; the error matrices are mirrored
with the hits, and not rotated by the <= 8 mrad azimuth change of the displacement).

Run on lnx4555 from outerML:
  FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64 \
    ../venv/bin/python hls4ml/reco/reco-study/fits.py [--check | --tune | --only test_disp]
"""
import importlib.util
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
FC = HERE.parents[1] / "fpga-config"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


D = module("fc_data", FC / "data.py")  # fpga-config datasets (jobs, hits-signal's displacement)
F3 = module("fit3d", HERE.parents[1] / "split-vs-3d" / "fit3d.py")  # helix, perigee conversions, FastFit-convention params
from pipeline_full import fit_helix_xyz_pca_linearized, wrap_angle_np  # noqa: E402

hs, GROUPS = D.hs, D.hs.GROUPS
EPS = (5e-4) ** 2  # cm^2
Z_DISK = 120.0  # cm, as hits-signal/data.py
MAT = float(os.environ.get("RS_MAT", 1.0))
NEW = 18  # appended columns


def cov3(c):
    """ph2 (xx, xy, yy, zz, yz, zx) -> 3x3"""
    xx, xy, yy, zz, yz, zx = c
    return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]])


def whiteners(C):
    """per hit A with A^T A = (C + EPS)^-1, and the long error axis [um]"""
    lam, U = np.linalg.eigh(C + EPS * np.eye(3))
    lam = np.maximum(lam, EPS)
    return (U / np.sqrt(lam)[:, None, :]).transpose(0, 2, 1), 1e4 * np.sqrt(lam[:, -1])


def traj(p, ds, kinks):
    """points of a helix that starts at the PCA of perigee p = (kappa, phi0, d, z0, tanl), with the direction kinked after each point:
    ds = transverse arc length from the previous point; kinks [n-1, 2] = (bending-plane, dip-plane) scattering angles"""
    k, f, d, z, tl = p
    P, out = np.array([d * np.sin(f), -d * np.cos(f), z]), []
    for i, s in enumerate(ds):
        chord = s * np.sinc(k * s / (2 * np.pi))  # 2 sin(k s / 2) / k, smooth at k -> 0
        P = P + np.array([chord * np.cos(f + k * s / 2), chord * np.sin(f + k * s / 2), tl * s])
        f += k * s
        out.append(P)
        if i < len(kinks):
            lam = np.arctan(tl)
            f += kinks[i, 0] / np.cos(lam)
            tl = np.tan(lam + kinks[i, 1])
    return np.array(out)


def theta0(radl, z, p, tl):
    """Highland width per hit: x/X0 = radL x path length (barrel: 1/sin(theta), disk: 1/|cos(theta)|)"""
    path = np.sqrt(1 + tl * tl) * np.where(np.abs(z) < Z_DISK, 1.0, 1 / max(abs(tl), 1e-3))
    x = np.maximum(radl * path, 1e-4)
    return 0.0136 / p * np.sqrt(x) * (1 + 0.038 * np.log(x))


def fit_wg(hits, C, radl, mat=None):
    """-> (W params, G params) in FastFit's conventions [c, eta, phi, d0, z0], chi2/ndf of each"""
    A, _ = whiteners(C)
    n = len(hits)
    a, b, c = np.linalg.lstsq(np.column_stack([hits[:, 0], hits[:, 1], np.ones(n)]), -(hits[:, :2] ** 2).sum(1), rcond=None)[0]
    xc, yc, R = F3.geo_circle(hits[:, :2], -a / 2, -b / 2, np.sqrt(a * a / 4 + b * b / 4 - c))
    dz, tanl, s = F3.zline(hits, xc, yc, R)
    p0 = F3.to_perigee(hits, xc, yc, R, dz, tanl, s)
    ds0 = np.diff(np.r_[0.0, s])
    white = lambda pts: np.einsum("nij,nj->ni", A, hits - pts).ravel()
    scale = np.r_[1e-4, 1e-3, 1e-3, 1e-3, 1e-3, np.full(n, 1.0)]
    w = least_squares(lambda q: white(traj(q[:5], q[5:], np.zeros((0, 2)))), np.r_[p0, ds0], method="lm", x_scale=scale,
                      xtol=1e-12, ftol=1e-12)
    pw = w.x[:5]
    out = [F3.params(hits, *F3.from_perigee(pw))]
    chi = [2 * w.cost / max(2 * n - 5, 1)]  # 2 measured coordinates per hit (the normal one is a plane constraint)
    mat = MAT if mat is None else mat
    if mat > 0 and n > 2:
        pt = 0.3 * 3.8 / (100 * abs(pw[0]))  # GeV: R = 1/|kappa| cm, B = 3.8 T
        th = np.sqrt(mat) * theta0(radl[:-1], hits[:-1, 2], pt * np.sqrt(1 + pw[4] ** 2), pw[4])
        res = lambda q: np.r_[white(traj(q[:5], q[5:5 + n], (q[5 + n:].reshape(-1, 2)))), q[5 + n:] / np.repeat(th, 2)]
        g = least_squares(res, np.r_[w.x, np.zeros(2 * (n - 1))], method="lm", x_scale=np.r_[scale, np.repeat(th, 2)], xtol=1e-12, ftol=1e-12)
        out.append(F3.params(hits, *F3.from_perigee(g.x[:5])))
        chi.append(2 * g.cost / max(2 * n - 5, 1))
    else:
        out.append(out[0]), chi.append(chi[0])
    return out, chi


def offsets(p, ff):
    """a fit's [c, eta, phi, d0, z0] relative to FastFit's, in train.py's target units"""
    return np.array([1e4 * (p[3] - ff[3]), 1e4 * (p[4] - ff[4]), 1e6 * wrap_angle_np(np.array([p[2] - ff[2]]))[0],
                     100 * (abs(p[0] / ff[0]) - 1), 1e4 * (p[1] - ff[1])])


def one(job):
    """(raw hit row, truth, delta, mirror, cov [6 slots, 6], radL [6]) -> (the 18 new columns, FastFit c, eta, d0, z0 to check the rows)"""
    row, truth, delta, mirror, cov, radl = job
    slots = [k for k, g in enumerate(GROUPS) if row[g["mask"]] > 0.5]
    hits = np.array([[row[GROUPS[k]["x"]], row[GROUPS[k]["y"]], row[GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    C = np.array([cov3(cov[k]) for k in slots])
    truth = np.array(truth, dtype=np.float64)
    if mirror:
        hits[:, 2] *= -1
        truth[[1, 4]] *= -1
        C[:, :2, 2] *= -1
        C[:, 2, :2] *= -1
    if delta:
        hits = hs.repropagate(hits, truth, delta)[0]
    out = np.zeros(NEW)
    _, long_axis = whiteners(C)
    out[10 + np.array(slots)] = np.log10(long_axis)
    ff = fit_helix_xyz_pca_linearized(hits).astype(np.float64)
    try:
        (pw, pg), chi = fit_wg(hits, C, radl[slots])
        out[:5], out[5:10], out[16:] = offsets(pw, ff), offsets(pg, ff), chi
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        out[:10] = np.nan
    return out, ff[[0, 1, 3, 4]]


def jobs(names):
    """name -> fit jobs, the same rows as fpga-config/data.py (FC_HITS_CSV = the reco CSV)"""
    from hitfeat import raw_hits
    assert "reco" in os.environ.get("FC_HITS_CSV", ""), "set FC_HITS_CSV to the reco CSV"
    R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    cov, radl = R["cov"][nh >= 3], R["aux"][nh >= 3, :, 0]  # fittable rows, as raw_hits(min_hits=3)
    snn = D.module("snn_train", HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    sp = np.load(hs.OUT / "split.npz")
    idx = dict(test_prompt=va, test_disp=va, hold_disp=sp["hold"], train_disp=np.tile(sp["fit"], hs.K))
    J = D.jobs()
    raw = raw_hits(os.environ["FC_HITS_CSV"]).astype(np.float64)
    out = {}
    for name in names:
        rows, T, d, m, _, _ = J[name]
        i = idx[name]
        assert np.array_equal(rows, raw[i]) and len(cov) == len(raw), name  # same rows as data.py
        out[name] = list(zip(rows, T, d, m, cov[i], radl[i]))
    return out


def check():
    """exact helices: W and G give the generating parameters. Synthetic barrel tracks with PS/2S-like hit errors and Highland kinks:
    W beats the equal-weight fit on z0 by > 5x, and G beats W on d0 at 5 GeV."""
    rng = np.random.default_rng(0)
    radii, pitch_long = np.array([25, 37, 52, 68, 86, 108.0]), np.array([0.04, 0.04, 0.04, 1.45, 1.45, 1.45])  # cm
    for _ in range(50):
        p = np.array([rng.choice([-1, 1]) / rng.uniform(300, 2e4), rng.uniform(-np.pi, np.pi), rng.uniform(-0.2, 0.2), rng.uniform(-10, 10),
                      rng.uniform(-1, 1)])
        s = np.sort(rng.uniform(20, 110, 6))
        hits = F3.helix(p, s)
        C = np.repeat(np.diag([1e-6, 1e-6, 1e-6])[None], 6, 0)
        (pw, pg), _ = fit_wg(hits, C, np.full(6, 0.03))
        want = F3.params(hits, *F3.from_perigee(p))
        for got in (pw, pg):
            err = np.abs(got - want) * [1e3, 1e5, 1e5, 1e4, 1e4]
            assert np.all(err < 0.5), (got, want)
    e = {k: [] for k in ("eq", "W", "G")}
    for _ in range(400):
        pt, tl, f0 = 5.0, rng.uniform(-0.8, 0.8), rng.uniform(-np.pi, np.pi)
        k = 0.3 * 3.8 / (100 * pt) * rng.choice([-1, 1])  # 1/cm
        p = np.array([k, f0, 0.0, 0.0, tl])
        th = theta0(np.full(5, 0.04), np.zeros(5), pt * np.sqrt(1 + tl * tl), tl)
        kinks = rng.normal(0, 1, (5, 2)) * th[:, None]
        # arc lengths to each barrel radius on the kinked path, by iteration
        ds = np.diff(np.r_[0, radii])
        for _ in range(4):
            pts = traj(p, ds, kinks)
            ds = ds * (radii - np.r_[0, radii[:-1]]) / np.maximum(np.diff(np.r_[0, np.hypot(pts[:, 0], pts[:, 1])]), 1e-6)
        pts = traj(p, ds, kinks)
        C = []
        for P, L in zip(pts, pitch_long):
            u = np.array([-P[1], P[0], 0]) / np.hypot(P[0], P[1])  # r-phi, along the strip pitch
            C.append(np.outer(u, u) * 30e-4 ** 2 + np.outer([0, 0, 1], [0, 0, 1]) * L ** 2 / 12)
        C = np.array(C)
        hits = pts + np.array([rng.multivariate_normal(np.zeros(3), c + EPS * np.eye(3)) for c in C])
        (pw, pg), _ = fit_wg(hits, C, np.full(6, 0.04))
        eq = fit_helix_xyz_pca_linearized(hits).astype(float)
        for key, q in (("eq", eq), ("W", pw), ("G", pg)):
            e[key].append([1e4 * q[3], 1e4 * q[4]])
    r = {k: np.std(np.array(v), 0) for k, v in e.items()}
    print("synthetic 5 GeV barrel, std of d0, z0 errors [um]:", {k: np.round(v, 1) for k, v in r.items()})
    assert r["W"][1] < r["eq"][1] / 5 and r["G"][0] < r["W"][0], r
    print("check ok")


def report(name, d, new):
    """1σ resolution of FastFit, W and G per parameter (train.py's targets and units), all tracks and barrel (|eta| < 0.9)"""
    T = module("fc_train", FC / "train.py")
    s68 = lambda v: np.diff(np.percentile(v, [15.87, 84.13]))[0] / 2
    b = d["eta"] < 0.9
    for i, t in enumerate(T.TARGETS):  # d0 z0 phi pt eta, the order of offsets()
        y, base = T.target(d, t), (1e4 * d["X"][:, 3] if t == "d0" else 0.0)
        e = [base - y, base + new[:, i] - y, base + new[:, 5 + i] - y]
        print(f"  {name} {t:4s} 1σ FastFit / W / G: " + " / ".join(f"{s68(v):.2f} ({s68(v[b]):.2f})" for v in e), flush=True)


def run(J):
    with Pool(int(os.environ.get("RS_PROCS", 100))) as pool:
        res = pool.map(one, J, chunksize=64)
    return np.array([r[0] for r in res]), np.array([r[1] for r in res])


def main():
    global MAT
    if "--check" in sys.argv:
        return check()
    if "--tune" in sys.argv:  # the scattering knob on the holdout
        J = jobs(["hold_disp"])["hold_disp"]
        d = dict(np.load(D.DATA / "hold_disp.npz"))
        for MAT in (0.25, 0.5, 1.0, 2.0, 4.0):
            print(f"MAT {MAT}", flush=True)
            report("hold_disp", d, run(J)[0])
        return
    names = [sys.argv[sys.argv.index("--only") + 1]] if "--only" in sys.argv else ["test_prompt", "test_disp", "hold_disp", "train_disp"]
    out_dir = FC / "data_recofit"
    out_dir.mkdir(exist_ok=True)
    for name, J in jobs(names).items():
        new, ff = run(J)
        d = dict(np.load(D.DATA / f"{name}.npz"))
        assert d["X"].shape[1] == 63 and np.allclose(ff, d["X"][:, [0, 1, 3, 4]], rtol=1e-6, atol=1e-7), name  # same tracks and hits
        bad = np.isnan(new).any(1)
        new[bad, :10] = 0.0  # failed fits (counted below) fall back to FastFit
        print(f"{name}: {len(new):,} rows, MAT {MAT}, failed fits {bad.sum()}", flush=True)
        report(name, d, new)
        d["X"] = np.c_[d["X"], new]
        np.savez_compressed(out_dir / f"{name}.npz", **d)


if __name__ == "__main__":
    main()
