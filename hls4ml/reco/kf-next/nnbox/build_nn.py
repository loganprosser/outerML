"""nnbox copy of kf-nn build_nn.py: + block "ep" (B1 EP-corrected along residual per stub slot, um; zeros when the feature file has none) and set "c_ep" = c_cov_res + ep.
kf-nn: feature npz (run_feat.py) -> net datasets.
  build_nn.py train OUT_PREFIX FEAT.npz coll hold_mod      rows of the sample, split by event: hold = (evt // 7) % hold_mod == 0 (about 1/hold_mod of the events) -> OUT_PREFIX_{train,hold}.npz
  build_nn.py test OUT.npz FEAT.npz coll                    all rows -> OUT.npz
Each npz: X [N, NCOL] (raw input columns of all sets), Y [N, 3 bases, 5 targets] corrections truth - base fit in the units of fpga-config/train.py (d0, z0 um; phi urad; pt % = 100 (pT_base/pT_true - 1); eta 1e-4),
Yd [N] direct d0 (um) in the FastFit convention, B [N, 3, 5] base fits (c, eta, phi global, d0, z0), truth T [N, 5] (c_t = 1/pT_true, eta, phi, d0 = -d0h, z0), pt, eta (truth), evt, ok.
Bases: 0 = FastFit (raw stubs), 1 = improved KF (K4c), 2 = official KF. Rows where any base is missing are dropped."""
import sys

import numpy as np

wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
TARGETS = ("d0", "z0", "phi", "pt", "eta")

# column blocks of X
BLOCKS = [("ff", 5), ("local", 24), ("cl", 4), ("kf", 5), ("kfsig", 5), ("kfcorr", 10), ("kfchi", 3), ("pat", 11), ("res", 36), ("off", 5), ("offchi", 2), ("ep", 6)]
OFFS, c0 = {}, 0
for k, d in BLOCKS:
    OFFS[k] = list(range(c0, c0 + d))
    c0 += d
NCOL = c0
SETS = {  # name -> columns
    "a_cl": OFFS["ff"] + OFFS["cl"],
    "a_local": OFFS["ff"] + OFFS["local"],
    "a_local_cl": OFFS["ff"] + OFFS["local"] + OFFS["cl"],
    "b_kf": OFFS["kf"],
    "b_cov": OFFS["kf"] + OFFS["kfsig"] + OFFS["kfcorr"] + OFFS["kfchi"] + OFFS["pat"],
    "c_cov_res": OFFS["kf"] + OFFS["kfsig"] + OFFS["kfcorr"] + OFFS["kfchi"] + OFFS["pat"] + OFFS["res"],
    "d_off": OFFS["off"] + OFFS["offchi"],
    "c_ep": OFFS["kf"] + OFFS["kfsig"] + OFFS["kfcorr"] + OFFS["kfchi"] + OFFS["pat"] + OFFS["res"] + OFFS["ep"],
}
BASE_OF = {"a": 0, "b": 1, "c": 1, "d": 2}  # first letter of the set name -> base fit


def rotate(p, rot):
    p = p.copy()
    p[:, 2] = wrap(p[:, 2] + rot)
    return p


def build(F, c):
    g = lambda k: F[f"c{c}_{k}"]
    ok = g("ok") & np.isfinite(g("ff")).all(1) & np.isfinite(g("kf")).all(1) & np.isfinite(g("off")).all(1) & np.isfinite(g("kf_res")).all(1) & np.isfinite(g("kf_sig")).all(1) & np.isfinite(g("cl")).all(1)
    rot = g("rot")[:, 0]
    ff, kf, off = g("ff"), g("kf"), g("off")
    X = np.zeros((len(ok), NCOL), np.float64)
    put = lambda k, v: X.__setitem__((slice(None), OFFS[k]), v)
    put("ff", rotate(ff, rot)), put("local", g("ff_local")), put("cl", g("cl"))
    put("kf", rotate(kf, rot)), put("kfsig", np.log10(np.maximum(g("kf_sig"), 1e-12))), put("kfcorr", g("kf_corr"))
    ch = g("kf_chi")
    put("kfchi", np.c_[np.log10(np.maximum(ch[:, 0], 1e-6)), np.log10(np.maximum(ch[:, 1], 1e-6)), ch[:, 2]])
    put("pat", g("pattern")), put("res", g("kf_res")), put("off", rotate(off, rot)), put("offchi", np.c_[np.log10(np.maximum(g("off_chi")[:, 0], 1e-6)), g("off_chi")[:, 1]])
    if f"c{c}_ep" in F:
        put("ep", g("ep"))
    B = np.stack([ff, kf, off], 1)  # global frame
    pt_t, eta_t, phi_t, d0_t, z0_t = F["pt"], F["eta"], F["phi"], -F["d0h"], F["z0h"]
    T = np.stack([1 / pt_t, eta_t, phi_t, d0_t, z0_t], 1)
    Y = np.zeros((len(ok), 3, 5))
    for b in range(3):
        Y[:, b, 0] = 1e4 * (d0_t - B[:, b, 3])
        Y[:, b, 1] = 1e4 * (z0_t - B[:, b, 4])
        Y[:, b, 2] = 1e6 * wrap(phi_t - B[:, b, 2])
        Y[:, b, 3] = 100 * (np.abs(1 / B[:, b, 0]) / pt_t - 1)
        Y[:, b, 4] = 1e4 * (eta_t - B[:, b, 1])
    ok &= np.isfinite(Y).all((1, 2)) & np.isfinite(X).all(1)
    return dict(X=X, Y=Y, Yd=1e4 * d0_t, B=B, T=T, pt=pt_t, eta=eta_t, phi=phi_t, d0h=F["d0h"], z0h=F["z0h"], evt=F["evt"], q=F["q"], ok=ok)


def save(path, D, m):
    np.savez_compressed(path, **{k: v[m] for k, v in D.items()})
    print(path, int(m.sum()), "rows", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    F = dict(np.load(a[2]))
    D = build(F, int(a[3]))
    if a[0] == "train":
        hold = (D["evt"] // 7) % int(a[4]) == 0
        save(a[1] + "_train.npz", D, D["ok"] & ~hold)
        save(a[1] + "_hold.npz", D, D["ok"] & hold)
    else:
        print("rows with all fits:", int(D["ok"].sum()), "of", len(D["ok"]))
        save(a[1], D, D["ok"])
