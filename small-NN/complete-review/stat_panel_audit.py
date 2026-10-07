"""Review audit: quantify holdout-tuning inflation of the 3c gates.

Checks:
 1. Budget sensitivity of gated-vs-alternative verdicts (phi, dz, c) with the
    DEPLOYED fallbacks (phi->XGB, dz->FastFit).
 2. Split-half threshold honesty: pick budget on half A, eval on half B.
 3. d0 exclude-gate: zero-predictor + same gate on the kept population
    (does hybrid+gate beat zero+gate?), oracle removal, random placebo.
 4. Union-trimmed (worst 1% by any method incl zero) RMSE for d0.
"""
import numpy as np
from scipy.stats import spearmanr
import sys
sys.path.insert(0, '/Users/logan/Documents/dev/classe/trackDL/outerML/small-NN/xgb_study')
from run_xgb_study import RESULTS, load_data, make_model, residuals_to_phys, wrap

d, train_idx, val = load_data()
x, residual = d["x"], d["residual"]
fast_raw, rot = d["fast_fit_raw"], d["rotation_angles"]
nn_pred, nn_sigma = d["nn_pred"], d["nn_sigma"]
nn_resid = d["nn_resid"]
truth = d["y_truth_raw"]

# XGB 700x5 (routing competitor)
scale = residual[train_idx].std(axis=0); scale[scale < 1e-12] = 1.0
preds = []
for k in range(5):
    m = make_model(700, 5, seed=42 + k)
    m.fit(x[train_idx], residual[train_idx, k] / scale[k])
    preds.append(m.predict(x[val]) * scale[k])
xgb_phys = residuals_to_phys(np.column_stack(preds), fast_raw, rot, val)

# hybrid A 25x3 on NN leftover (deploy size)
nn_pred_rot = d["nn_pred_rot"]
x_hyb = np.concatenate([x, nn_pred_rot, nn_sigma], axis=1)
leftover = residual - nn_resid
hyb = []
lscale = leftover[train_idx].std(axis=0); lscale[lscale < 1e-12] = 1.0
for k in range(5):
    m = make_model(25, 3, seed=42 + k)
    m.fit(x_hyb[train_idx], leftover[train_idx, k] / lscale[k])
    hyb.append(m.predict(x_hyb[val]) * lscale[k])
tot = nn_resid[val] + np.column_stack(hyb)
tot[:, 2] = wrap(tot[:, 2])
hyb_phys = residuals_to_phys(tot, fast_raw, rot, val)

nn_phys = nn_pred[val]; fast_phys = fast_raw[val]
truth_val = truth[val]; sigma_val = nn_sigma[val]
n = len(val)
print(f"n_val={n}")

err = {}
for nm, p in dict(NN=nn_phys, XGB=xgb_phys, FastFit=fast_phys, HYB=hyb_phys).items():
    e = p - truth_val; e[:, 2] = wrap(e[:, 2]); err[nm] = e

def rmse(e, k=1.0): return float(np.sqrt(np.mean((np.asarray(e)*k)**2)))

print("\n=== 1. budget sensitivity, deployed fallbacks ===")
# phi (t=2, mrad): gated NN w/ XGB fallback; competitor XGB
t = 2; k = 1e3
s = sigma_val[:, t]
order = np.argsort(s)[::-1]
print(f"phi: XGB={rmse(err['XGB'][:,t],k):.4f} mrad  NNungated={rmse(err['NN'][:,t],k):.4f}")
for f in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02):
    nf = max(1, int(round(f*n)))
    eg = np.where(order[:nf] >= 0, 0, 0)  # placeholder
    flagged = np.zeros(n, bool); flagged[order[:nf]] = True
    e_g = np.where(flagged, err['XGB'][:, t], err['NN'][:, t])
    print(f"  phi gated@{100*f:.2f}% (XGB fb) rmse={rmse(e_g,k):.4f}")
# dz (t=4, mm): gated NN w/ FastFit fallback; competitor FastFit
t = 4; k = 1e3
s = sigma_val[:, t]; order = np.argsort(s)[::-1]
print(f"dz: FastFit={rmse(err['FastFit'][:,t],k):.3f} mm  NNungated={rmse(err['NN'][:,t],k):.3f}")
for f in (0.001, 0.005, 0.02, 0.05):
    nf = max(1, int(round(f*n)))
    flagged = np.zeros(n, bool); flagged[order[:nf]] = True
    e_g = np.where(flagged, err['FastFit'][:, t], err['NN'][:, t])
    print(f"  dz gated@{100*f:.2f}% (FF fb) rmse={rmse(e_g,k):.3f}")

print("\n=== 2. split-half threshold honesty (phi, XGB fallback) ===")
t = 2; k = 1e3
rng = np.random.default_rng(0)
perm = rng.permutation(n)
A, B = perm[:n//2], perm[n//2:]
BUDGETS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
def gated_rmse(idx, f, fallback):
    s = sigma_val[idx, t]; o = np.argsort(s)[::-1]
    nf = max(1, int(round(f*len(idx))))
    flagged = np.zeros(len(idx), bool); flagged[o[:nf]] = True
    e_g = np.where(flagged, err[fallback][idx, t], err['NN'][idx, t])
    return rmse(e_g, k)
for half, other, nm in ((A, B, 'A->B'), (B, A, 'B->A')):
    best_f = min(BUDGETS, key=lambda f: gated_rmse(half, f, 'XGB'))
    print(f"  tune on {nm[0]}: best budget {100*best_f:.2f}% -> other-half rmse "
          f"{gated_rmse(other, best_f, 'XGB'):.4f} (XGB other-half {rmse(err['XGB'][other,t],k):.4f})")

print("\n=== 3. d0 exclude-gate audit (t=3) ===")
t = 3; k = 1e4
s = sigma_val[:, t]
order = np.argsort(s)[::-1]
e_h = err['HYB'][:, t]; e_n = err['NN'][:, t]
ty = truth_val[:, t]
e_zero = -ty  # zero predictor error = -truth
nf = max(1, int(round(0.0005*n)))
flagged = np.zeros(n, bool); flagged[order[:nf]] = True
print(f"flagged {flagged.sum()} tracks (0.05% budget); sigma>=25um flags {(s>=25).sum()}")
print(f"  HYB ungated rmse={rmse(e_h,k):.3f}  -> exclude-gated {rmse(e_h[~flagged],k):.3f} um")
print(f"  NN  ungated rmse={rmse(e_n,k):.3f}  -> same-gate  {rmse(e_n[~flagged],k):.3f} um")
print(f"  ZERO ungated rmse={rmse(e_zero,k):.3f} -> same-gate  {rmse(e_zero[~flagged],k):.3f} um")
print(f"  ZERO MAE ungated={np.mean(abs(e_zero))*1e4:.3f} -> same-gate {np.mean(abs(e_zero[~flagged]))*1e4:.3f} um")
print(f"  HYB MAE same-gate={np.mean(abs(e_h[~flagged]))*1e4:.3f} um  NN MAE same-gate={np.mean(abs(e_n[~flagged]))*1e4:.3f} um")
# oracle: drop worst nf by |hyb error|
ow = np.argsort(np.abs(e_h))[::-1][:nf]
print(f"  oracle drop worst-{nf} by HYB err: {rmse(np.delete(e_h,ow),k):.3f} um")
ow0 = np.argsort(np.abs(e_zero))[::-1][:nf]
print(f"  zero + oracle drop worst-{nf} by |d0|: {rmse(np.delete(e_zero,ow0),k):.3f} um (removes real displaced tracks)")
# random placebo
rfl = np.random.default_rng(1).choice(n, nf, replace=False)
print(f"  HYB + random-{nf} drop: {rmse(np.delete(e_h,rfl),k):.3f} um")
# overlap: are sigma-flagged the same as error-flagged?
oe = np.argsort(np.abs(e_h))[::-1][:nf]
print(f"  sigma-top{nf} vs err-top{nf} overlap: {len(set(order[:nf]) & set(oe))}/{nf}")
# what are the flagged tracks' true d0?
print(f"  flagged |true d0| um: {np.sort(np.abs(ty[order[:nf]])*1e4).round(1)}")
print(f"  flagged |HYB err| um: {np.sort(np.abs(e_h[order[:nf]])*1e4).round(1)}")

print("\n=== 4. union-trimmed (worst 1% by ANY method incl zero) d0 ===")
abserr = {nm: np.abs(err[nm][:, t]) for nm in err}
abserr['ZERO'] = np.abs(e_zero)
worst = np.zeros(n, bool)
for nm, a in abserr.items():
    worst |= a > np.quantile(a, 0.99)
keep = ~worst
print(f"  keep {keep.sum()}/{n}")
for nm, a in abserr.items():
    print(f"  {nm:8s} union-trimmed rmse = {np.sqrt(np.mean((a[keep]*1e4)**2)):.3f} um, MAE {np.mean(a[keep])*1e4:.3f}")
r_hyb = np.corrcoef(hyb_phys[:, t][keep], ty[keep])[0, 1]
r_nn = np.corrcoef(nn_phys[:, t][keep], ty[keep])[0, 1]
print(f"  r (kept): HYB {r_hyb:.3f}  NN {r_nn:.3f}")

print("\n=== 5. sigma>=25um threshold vs deployed recipe consistency ===")
print(f"  sigma_d0>=25um on holdout: {(sigma_val[:,3]>=25).sum()} tracks = {100*(sigma_val[:,3]>=25).mean():.3f}%")
print(f"  sigma_d0 quantiles (um): p99={np.quantile(sigma_val[:,3],0.99):.2f} p99.9={np.quantile(sigma_val[:,3],0.999):.2f} max={sigma_val[:,3].max():.1f}")
