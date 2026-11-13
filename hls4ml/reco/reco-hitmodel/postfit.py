"""Post-fit correction beyond the lookup table: the LUT subtracts the median error per (charge, |eta| bin, |c| octile) of the fit.  Here a gradient-boosted
regressor of the fit's own error (median loss) from quantities the fit knows: its parameters (c, eta, phi, d0, z0), predicted sigma, chi2, ndf, the dropped
hit, and per-track hit counts by class (even-width endcap clusters etc.).  Trained on the 48k training-row fits, scored on the test tracks.
usage (run.sh): postfit.py <model>   -> postfit_<model>.json"""
import json
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import hmfit as HF
import finaleval as FE
import evaluate as EV

HERE, FC, T5 = HF.HERE, FE.FC, EV.TARGETS


def feats(f, split_kept, F, cid):
    o = f["out"][:, f["V"].index("R2 chosen")]
    base = np.column_stack([o[:, 0], np.abs(o[:, 0]), o[:, 1], o[:, 2], o[:, 3], o[:, 4], o[:, 10:15], o[:, 15], o[:, 16], o[:, 17], np.sign(o[:, 0])])
    ok = F["row"][split_kept][:, :, :, 0] >= 0
    n = np.stack([ok.sum((1, 2)), ok[:, 0].sum(1), ok[:, 1].sum(1)], 1)
    c = cid[split_kept][:, :, :, 0]
    cnt = np.stack([((c == k) & ok).sum((1, 2)) for k in np.unique(cid[cid >= 0])], 1)
    return np.column_stack([base, n, cnt])


def run(model):
    F = dict(np.load(HERE / "hmfeat.npz"))
    cid = HF.class_id(F)
    ftr = FE.load(model, "train_disp")
    ktr = np.load(HERE / "fits_hm" / f"{model}_train_disp.npz")["kept"]
    tr = dict(np.load(FC / "data_reco" / "train_disp.npz"))
    n_tr = len(tr["d0"])
    tr = {k: v[ftr["rows"]] for k, v in tr.items()}
    mirrored = (ftr["rows"] // (n_tr // EV.T.K_COPIES)) % 2 == 1
    E_tr = EV.mu_errors(ftr, tr)["R2 chosen"]
    Xtr = feats(ftr, ktr, F, cid)
    EV.LUT_BASES = FE.BASES
    out = {}
    for split in ("test_disp", "test_prompt"):
        f = FE.load(model, split)
        k = np.load(HERE / "fits_hm" / f"{model}_{split}.npz")["kept"]
        d = dict(np.load(FC / "data_reco" / f"{split}.npz"))
        E = EV.mu_errors(f, d)
        reg = EV.regions(d["eta"], d["pt"])
        Xte = feats(f, k, F, cid)
        res = {"R2 chosen": {t: EV.scores(E["R2 chosen"][t], reg) for t in T5}}
        corr = {}
        for t in T5:
            use = np.isfinite(E_tr[t]) & np.isfinite(Xtr).all(1) & ((~mirrored) if t == "z0" else True)
            y = E_tr[t][use]
            lo, hi = np.percentile(y, [0.5, 99.5])  # clip the tails of the training target
            m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=100,
                                              random_state=0).fit(Xtr[use], np.clip(y, lo, hi))
            corr[t] = EV.corrected(E["R2 chosen"][t], m.predict(np.nan_to_num(Xte)), t)
        res["R2 chosen + GBDT"] = {t: EV.scores(corr[t], reg) for t in T5}
        out[split] = res
    json.dump(out, open(HERE / f"postfit_{model}.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    run(sys.argv[1])
