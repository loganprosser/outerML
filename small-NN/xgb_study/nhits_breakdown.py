"""Where does plain XGB fail? Break d0 RMSE down by n_hits and band.

Retrains the study's 700x5 XGB on the d0 residual (seed 42, same config),
plus the small 25x3 hybrid-A boost, and compares against FastFit and the NN
straight from data.npz. Also reports correlation r (the OLD study's metric).
"""
import json

import numpy as np
import xgboost as xgb

D0 = 3  # pca_c, pca_eta, pca_phi, pca_dxy, pca_dz

with np.load("data.npz") as d:
    x = d["x"]
    residual = d["residual"]
    y_truth = d["y_truth_raw"]
    fast_raw = d["fast_fit_raw"]
    n_hits = d["n_hits"]
    abs_eta = d["abs_eta"]
    nn_pred = d["nn_pred"]          # raw frame; d0 is rotation-invariant
    nn_resid = d["nn_resid"]        # rotated frame; d0 unchanged
    nn_sigma = d["nn_sigma"]
    nn_pred_rot = d["nn_pred_rot"]
    train_idx = d["train_idx"]
    val = d["val_idx"]

tr = residual[train_idx, D0]
std = tr.std()


def make_model(n_estimators, max_depth, seed):
    return xgb.XGBRegressor(
        objective="reg:pseudohubererror", n_estimators=n_estimators,
        learning_rate=0.035, max_depth=max_depth, min_child_weight=12,
        subsample=0.82, colsample_bytree=0.85, reg_lambda=4.0,
        reg_alpha=0.02, tree_method="hist", n_jobs=8, random_state=seed)


# plain XGB on the d0 residual (seed 42 + 3, as in the study: seed+k per target)
m = make_model(700, 5, 42 + 3)
m.fit(x[train_idx], tr / std)
xgb_resid = m.predict(x[val]) * std
xgb_d0 = fast_raw[val, D0] + xgb_resid

# small hybrid-A boost (25 trees x depth 3) on the NN leftover
leftover = residual[:, D0] - nn_resid[:, D0]
lt = leftover[train_idx]
lstd = lt.std()
x_hyb = np.concatenate([x, nn_pred_rot, nn_sigma], axis=1)
mh = make_model(25, 3, 42 + 3)
mh.fit(x_hyb[train_idx], lt / lstd)
hyb_d0 = (fast_raw[val, D0] + nn_resid[val, D0]
          + mh.predict(x_hyb[val]) * lstd)

nn_d0 = nn_pred[val, D0]
truth = y_truth[val, D0]
fast_d0 = fast_raw[val, D0]
nh = n_hits[val]
eta = abs_eta[val]

BANDS = {"barrel": (0.0, 0.9), "transition": (0.9, 2.2), "endcap": (2.2, 2.8)}


def rmse(err):
    return float(np.sqrt(np.mean(err ** 2)) * 1e4)


def corr(pred, t):
    if pred.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(pred, t)[0, 1])


def report(mask, label):
    t = truth[mask]
    rows = [
        ("FastFit", fast_d0[mask], t - fast_d0[mask]),
        ("NN", nn_d0[mask], t - nn_d0[mask]),
        ("XGB700x5", xgb_d0[mask], t - xgb_d0[mask]),
        ("hyb25x3", hyb_d0[mask], t - hyb_d0[mask]),
    ]
    parts = [f"{n}: {rmse(e):7.1f}um r={corr(p, t):+.3f}" for n, p, e in rows]
    print(f"{label:22s} n={mask.sum():5d}  " + "  |  ".join(parts))


print("=== overall (sanity: should match study: NN 12.1, XGB 52.7) ===")
report(np.ones(len(val), bool), "overall")

print("\n=== by n_hits ===")
for k in (3, 4, 5, 6):
    report(nh == k, f"n_hits={k}")

print("\n=== by band ===")
for b, (lo, hi) in BANDS.items():
    report((eta >= lo) & (eta < hi), b)

print("\n=== band x n_hits (d0 RMSE um) ===")
methods = [("FastFit", fast_d0), ("NN", nn_d0), ("XGB700x5", xgb_d0),
           ("hyb25x3", hyb_d0)]
hdr = f"{'group':16s}" + "".join(f"{n:>10s}" for n, _ in methods)
print(hdr)
for b, (lo, hi) in BANDS.items():
    for k in (3, 4, 5, 6):
        msk = ((eta >= lo) & (eta < hi)) & (nh == k)
        if msk.sum() < 30:
            continue
        cells = "".join(f"{rmse(truth[msk]-p[msk]):10.1f}" for _, p in methods)
        print(f"{b+' '+str(k)+'h':16s}{cells}")
