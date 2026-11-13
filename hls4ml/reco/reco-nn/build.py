"""reco-nn step 2: assemble NN datasets from feat/<split>.npz (fits + per-hit residuals), hitfeat_tracks (per-hit characteristics) and
fpga-config/data_reco (truth).  Writes ds/<split>.npz: X [N, NCOL] float32 (raw, unscaled), e [N,5] error of the R2 chosen fit (units of
evaluate.py, NO LUT), aux truth (pt, eta |eta|, c_t, d0, z0, phi_t).  COLS (cols.json) names the columns and the three input sets."""
import json, sys
from pathlib import Path
import numpy as np
import evaluate as EV

HERE = Path(__file__).resolve().parent
FC = EV.FC
HM = HERE.parent / "reco-hitmodel"
T5 = EV.TARGETS


def hitfeat_cols():
    return ["odd", "known", "sig_ratio", "ncand", "alt", "g2S_b", "gPS_flat", "gPS_tilt", "g2S_e", "gPS_e", "abs_tan_x", "layer", "pos"]


def build(split, hf, imap):
    f = np.load(HERE / "feat" / f"{split}.npz")
    d = dict(np.load(FC / "data_reco" / f"{split}.npz"))
    rows, trk, out, hit = f["rows"], f["kept"], f["out"], f["hit"]
    assert np.array_equal(imap[f"{split}_track"][rows], trk)
    d = {k: v[rows] for k, v in d.items()}
    ok = np.isfinite(out[:, 0])
    # global
    glob = np.c_[out[:, :5], out[:, 10:15], np.log10(np.maximum(out[:, 15], 1e-6)), out[:, 16], hit[:, :, 0].sum(1), (out[:, 17] >= 0)]
    gname = ["c", "eta", "phi", "d0", "z0", "sd0", "sz0", "sphi", "spt", "seta", "logchi2", "ndf", "nhit", "dropped"]
    # per hit residual block
    have = hit[:, :, 0] > 0.5
    res = np.stack([have, hit[:, :, 1], hit[:, :, 2], hit[:, :, 3], hit[:, :, 5]], -1)  # have, n0, n1, n2, dropped
    rname = ["have", "n0", "n1", "n2", "drop"]
    # per hit characteristics
    c = np.maximum(hit[:, :, 6], 0).astype(int)
    S, K = np.meshgrid(np.arange(2), np.arange(6), indexing="ij")
    S, K = np.broadcast_to(S.ravel()[None], c.shape), np.broadcast_to(K.ravel()[None], c.shape)
    T = np.broadcast_to(trk[:, None], c.shape)
    g = lambda name: hf[name][T, S, K, c].astype(np.float64)
    odd, known = g("width_parity_odd"), g("parity_known_to_fpga")
    kind, geom = g("module_kind"), g("geometry")
    grp = np.where(geom == 2, np.where(kind == 0, 3, 4), np.where(kind == 0, 0, np.where(geom == 0, 1, 2)))
    feat = [np.where(known > 0.5, odd, 0.5), known, g("sigma_class_um") / g("sigma_stated_um"), g("ncand") / 4.0, (c > 0).astype(float)]
    feat += [(grp == i).astype(float) for i in range(5)] + [np.abs(g("tan_x")), g("layer") / 6.0, g("pos_in_pitch")]
    feat = np.stack(feat, -1) * have[..., None]
    feat = np.nan_to_num(feat)
    hv = have.astype(float)
    n1 = res[..., 2]
    summ = np.c_[[(feat[..., 5 + i]).sum(1) for i in range(5)]].T                                   # hits per module group
    known = feat[..., 1] > 0.5
    summ = np.c_[summ, (hv * known * (feat[..., 0] > 0.75)).sum(1), (hv * known * (feat[..., 0] < 0.25)).sum(1), (hv * ~known).sum(1),  # odd / even known, unknown parity
                 (n1 ** 2 * hv).sum(1), np.abs(n1 * hv).max(1), (feat[..., 3] > 0.3).sum(1), feat[..., 4].sum(1),                       # chi2 pitch, max |n1|, ambiguous slots, chosen != first
                 (feat[..., 2] * hv).sum(1) / np.maximum(hv.sum(1), 1), np.where(have, feat[..., 2], 9).min(1), (feat[..., 10] * hv).sum(1) / np.maximum(hv.sum(1), 1)]
    sname = ["n_2Sb", "n_PSflat", "n_PStilt", "n_2Se", "n_PSe", "n_odd", "n_even", "n_unk", "chi2_pitch", "max_n1", "n_amb", "n_alt", "mean_sig_ratio", "min_sig_ratio", "mean_abs_tanx"]
    X = np.c_[glob, res.reshape(len(res), -1), feat.reshape(len(feat), -1), summ].astype(np.float32)
    nres, nfeat = res.shape[2], feat.shape[2]
    names = gname + [f"{n}_{h}" for h in range(12) for n in rname] + [f"{n}_{h}" for h in range(12) for n in hitfeat_cols()]
    ng, nr = len(gname), 12 * nres
    cols = dict(names=names, glob=list(range(ng)), res=list(range(ng, ng + nr)), feat=list(range(ng + nr, ng + nr + 12 * nfeat)), sum=list(range(ng + nr + 12 * nfeat, ng + nr + 12 * nfeat + len(sname))))
    names += sname; cols["names"] = names
    ff = dict(out=out[:, None, :], V=["R2 chosen"])
    E = EV.mu_errors(ff, d)["R2 chosen"]
    e = np.stack([E[t] for t in T5], 1)
    aux = {k: d[k] for k in ("pt", "eta", "c_t", "d0", "z0", "phi_t")}
    return X, e, aux, cols, ok


if __name__ == "__main__":
    hf = dict(np.load(HM / "hitfeat_tracks.npz"))
    imap = dict(np.load(HM / "index_map.npz"))
    (HERE / "ds").mkdir(exist_ok=True)
    for split in sys.argv[1:]:
        X, e, aux, cols, ok = build(split, hf, imap)
        mirror = imap[f"{split}_mirror"][np.load(HERE / "feat" / f"{split}.npz")["rows"]]
        np.savez_compressed(HERE / "ds" / f"{split}.npz", X=X, e=e, ok=ok, mirror=mirror, **aux)
        json.dump(cols, open(HERE / "ds" / "cols.json", "w"))
        print(split, X.shape, "fit failures", (~ok).sum(), "s68 e:", [round(float(EV.s68(e[ok, i])), 3) for i in range(5)], flush=True)
