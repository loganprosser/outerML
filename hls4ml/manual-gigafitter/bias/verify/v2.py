"""verification part 2: sim-file rot vs reco rot (phi_t frame), field recalibration with the reco rot, train/test disjointness by reco_hits row index. Run: bash run.sh verify/v2.py"""
import json, math
from pathlib import Path
import numpy as np, torch
import gf as G
import field as FL
HERE = Path(__file__).resolve().parent.parent
M = HERE.parent
def s68(x):
    x = x[np.isfinite(x)]; p = np.percentile(x, [15.87, 84.13]); return float((p[1] - p[0]) / 2)
R = {}
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
for ds in ("test_disp", "test_prompt", "train_disp"):
    rr, ss = np.load(M / "data" / f"{ds}.npz"), np.load(HERE / "data" / f"{ds}_sim.npz")
    n = 43658 if ds == "train_disp" else len(rr["rot"])
    dr = 1e3 * wrap(ss["rot"][:n] - rr["rot"][:n])
    R[f"rot_sim_minus_reco_mrad_{ds}"] = dict(median=float(np.median(dr)), median_abs=float(np.median(np.abs(dr))), s68=s68(dr), P99_abs=float(np.percentile(np.abs(dr), 99)), max_abs=float(np.abs(dr).max()))
    if ds != "train_disp":
        fs = np.load(HERE / "data" / f"fit_{ds}_sim.npz")["e"][:, 2]; fx = np.load(HERE / "data" / f"fix_{ds}_sim.npz")["e_fix"][:, 2]
        R[f"sim_phi_s68_mrad_{ds}"] = dict(as_stored_plain=s68(fs), reco_frame_plain=s68(fs - dr), as_stored_fix=s68(fx), reco_frame_fix=s68(fx - dr))
# train / test disjoint by reco_hits row
it = np.load(HERE / "data" / "train_disp_sim.npz")["idx"]; ie = np.load(HERE / "data" / "test_disp_sim.npz")["idx"]; ih = np.load(HERE / "data" / "hold_disp_sim.npz")["idx"]
R["idx_overlap"] = dict(train_test=int(len(np.intersect1d(it, ie))), hold_test=int(len(np.intersect1d(ih, ie))), train_hold=int(len(np.intersect1d(it, ih))), n_unique_train=int(len(np.unique(it))), n_test=int(len(np.unique(ie))))
# field recalibration: as field.calibrate, but the true helix uses the reco-frame rot (phi_t's frame)
D = np.load(HERE / "data" / "train_disp_sim.npz"); Rr = np.load(M / "data" / "train_disp.npz")
nmax = 43658
sel = np.where(D["pt"][:nmax] >= 15.0)[0]
def calib(rot):
    b = {k: torch.tensor(D[k][sel], dtype=torch.float64) for k in ("h", "mk", "d0", "z0", "c_t", "eta_t", "phi_t")}
    b["rot"] = torch.tensor(rot[sel], dtype=torch.float64)
    p, s = FL.true_helix(b)
    mk = b["mk"] > 0
    P, _, _ = G.helix(p, s * b["mk"])
    y = (b["h"][..., :2] - P[..., :2])[mk].reshape(-1).numpy()
    A = np.stack([FL.delta_quad(p, s, lambda z, j=j: (z.clamp(max=270.0) / 100) ** (2 * j))[mk].reshape(-1).numpy() for j in (1, 2, 3)], 1)
    pair = lambda v: np.hypot(v[0::2], v[1::2])
    beta = np.zeros(3)
    for cut in (0.3, 0.1, 0.05, 0.03, 0.03):
        k2 = np.repeat(pair(y - A @ beta) < cut, 2)
        beta = np.linalg.solve(A[k2].T @ A[k2], A[k2].T @ y[k2])
    return beta, int(k2.sum() // 2), [1e4 * float(np.quantile(pair(y - A @ beta), q)) for q in (.5, .9)]
bs = calib(D["rot"]); br = calib(Rr["rot"])
z = np.array([0, 100, 150, 200, 220, 250.0])
R["calib"] = dict(stored=FL.load_table().tolist(), mine_sim_rot=bs[0].tolist(), mine_reco_rot=br[0].tolist(), n_used=[bs[1], br[1]], resid_um_P50_P90=[bs[2], br[2]],
                  B_eff_stored=(3.811 * (1 + FL.beta_poly(FL.load_table(), z))).tolist(), B_eff_reco_rot=(3.811 * (1 + FL.beta_poly(br[0], z))).tolist(), z=z.tolist())
json.dump(R, open(HERE / "verify" / "v2.json", "w"), indent=1)
print(json.dumps(R, indent=1))
