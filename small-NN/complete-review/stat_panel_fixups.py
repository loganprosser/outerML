"""Fix-up checks: sigma units, deployed 25um veto arm on holdout + new samples,
part-1 val split outlier audit, endcap phi CI."""
import numpy as np

# --- 1. sigma_d0 units + deployed veto arm on the muon holdout ---
d = np.load('/Users/logan/Documents/dev/classe/trackDL/outerML/small-NN/xgb_study/data.npz', allow_pickle=True)
val = d['val_idx']
sig_d0_um = d['nn_sigma'][val, 3] * 1e4   # cm -> um
print("=== sigma_d0 on muon holdout (n=%d) ===" % len(val))
print(f"  um: p50={np.percentile(sig_d0_um,50):.3f} p90={np.percentile(sig_d0_um,90):.3f} "
      f"p99={np.percentile(sig_d0_um,99):.3f} p99.9={np.percentile(sig_d0_um,99.9):.3f} "
      f"p99.95={np.percentile(sig_d0_um,99.95):.3f} max={sig_d0_um.max():.1f}")
print(f"  sigma>=25um: {(sig_d0_um>=25).sum()} tracks ({100*(sig_d0_um>=25).mean():.4f}%)")
print(f"  top-0.05% budget = {max(1,int(round(0.0005*len(val))))} tracks -> threshold "
      f"{np.sort(sig_d0_um)[::-1][max(1,int(round(0.0005*len(val))))-1]:.3f} um")
# The exclude-gated 8.58/8.62 used top-0.05% RANK; the deployed veto uses 25um ABSOLUTE.
# What does the deployed 25um arm alone achieve on the holdout?
nn = d['nn_pred'][val, 3] * 1e4
ty = d['y_truth_raw'][val, 3] * 1e4
e = nn - ty
keep25 = sig_d0_um < 25
print(f"  NN RMSE with sigma<25um kept only: {np.sqrt(np.mean(e[keep25]**2)):.3f} um (n kept {keep25.sum()})")
rank_keep = np.ones(len(val), bool); rank_keep[np.argsort(sig_d0_um)[::-1][:6]] = False
print(f"  NN RMSE with top-6-sigma excluded: {np.sqrt(np.mean(e[rank_keep]**2)):.3f} um")
print(f"  NN RMSE ungated: {np.sqrt(np.mean(e**2)):.3f} um; zero: {np.sqrt(np.mean(ty**2)):.3f} um")

# --- 2. deployed veto arm on new samples (clean_prompt) ---
for tag, f in (("6pion", "6pion_arrays.npz"), ("ttbar", "ttbar_arrays.npz")):
    nd = np.load(f'/Users/logan/Documents/dev/classe/trackDL/outerML/small-NN/newdata/{f}', allow_pickle=True)
    print(f"\n=== {tag}: keys {sorted(nd.keys())}")
    for k in nd.keys():
        print('  ', k, nd[k].shape if hasattr(nd[k],'shape') else '', end='')
    print()
    break
