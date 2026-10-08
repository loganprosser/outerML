"""Diagnose the transformer's endcap failure (d64_L4_hetero_s42 vs MLP).

Question: barrel med ~8um (near-MLP) but endcap med ~88um.  Why?
Hypotheses:
  H1: fewer hits in endcap -> padding-mask interaction
  H2: phi/rotation structure -- endcap tracks have extreme residuals that the
      attention can't regress
  H3: the transformer OVERFITS the barrel (majority population) and
      under-fits the endcap (minority)
  H4: FastFit itself is much worse in endcap and the transformer just fails
      to correct (residual structure too sharp)

Run: ../../SimToRecoDL/venv/bin/python diagnose_endcap.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tr_common import TRConfig, build_model, load_bundle, predict_split  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs_tr"


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    bundle = load_bundle()

    # transformer
    cfg = TRConfig(d_model=64, n_layers=4, hetero=True, seed=42,
                   name="d64_L4_hetero_s42")
    model = build_model(cfg).to(device)
    ckpt = torch.load(RUNS / "d64_L4_hetero_s42" / "state.pt",
                      map_location=device)
    model.load_state_dict(ckpt["final_state"])
    model.eval()
    tr_pred, tr_sig, _, _ = predict_split(model, bundle, device, "val")

    truth = bundle.truth_phys_val.numpy()
    fast = bundle.fast_val.numpy()
    ae = bundle.abs_eta_val
    nh = bundle.n_hits_val

    # d0 errors
    def d0_err(pred):
        e = pred[:, 3] - truth[:, 3]
        return e * 1e4  # um

    e_tr = d0_err(tr_pred.numpy())
    e_ff = d0_err(fast)

    endcap = ae >= 2.2
    barrel = ae < 0.9
    trans = (ae >= 0.9) & (ae < 2.2)

    print("=" * 70)
    print("POPULATION / HIT COUNTS")
    print(f"{'band':12s} {'n':>7s} {'med nhits':>9s} {'%<4hits':>8s} {'%6hits':>7s}")
    for nm, m in [("barrel", barrel), ("transition", trans), ("endcap", endcap)]:
        print(f"{nm:12s} {m.sum():>7,} {np.median(nh[m]):>9.1f} "
              f"{100*(nh[m]<4).mean():>7.1f}% {100*(nh[m]==6).mean():>6.1f}%")

    print("=" * 70)
    print("D0 ERROR BY BAND: FastFit vs Transformer")
    print(f"{'band':12s} {'FF med':>8s} {'FF p99':>8s} {'TR med':>8s} {'TR p99':>8s} {'TR/FF med':>9s}")
    for nm, m in [("barrel", barrel), ("transition", trans), ("endcap", endcap)]:
        print(f"{nm:12s} {np.median(np.abs(e_ff[m])):>8.1f} {np.quantile(np.abs(e_ff[m]),.99):>8.1f} "
              f"{np.median(np.abs(e_tr[m])):>8.1f} {np.quantile(np.abs(e_tr[m]),.99):>8.1f} "
              f"{np.median(np.abs(e_tr[m]))/max(np.median(np.abs(e_ff[m])),1e-9):>9.2f}")

    print("=" * 70)
    print("ENDCAP D0 ERROR BY N_HITS (transformer)")
    print(f"{'nhits':>6s} {'n':>7s} {'TR med':>8s} {'TR p99':>8s} {'FF med':>8s}")
    for k in range(3, 7):
        m = endcap & (nh == k)
        if m.sum() == 0:
            continue
        print(f"{k:>6d} {m.sum():>7,} {np.median(np.abs(e_tr[m])):>8.1f} "
              f"{np.quantile(np.abs(e_tr[m]),.99):>8.1f} {np.median(np.abs(e_ff[m])):>8.1f}")

    print("=" * 70)
    print("BARREL D0 ERROR BY N_HITS (transformer)")
    for k in range(3, 7):
        m = barrel & (nh == k)
        if m.sum() == 0:
            continue
        print(f"{k:>6d} {m.sum():>7,} {np.median(np.abs(e_tr[m])):>8.1f} "
              f"{np.quantile(np.abs(e_tr[m]),.99):>8.1f} {np.median(np.abs(e_ff[m])):>8.1f}")

    print("=" * 70)
    print("ENDCAP: how much of the error is a FEW outlier tracks?")
    # sorted |err| decomposition
    e_abs = np.abs(e_tr[endcap])
    e_sorted = np.sort(e_abs)[::-1]
    n = len(e_abs)
    tot = (e_abs ** 2).sum()
    for frac in [0.001, 0.005, 0.01, 0.05]:
        k = max(1, int(n * frac))
        share = (e_sorted[:k] ** 2).sum() / tot
        print(f"  top {frac*100:.1f}% of endcap tracks ({k:,}) hold {100*share:.1f}% of squared error")
    print(f"  endcap rmse={np.sqrt(tot/n):.1f}um  med={np.median(e_abs):.1f}um  p90={np.quantile(e_abs,.9):.1f}um p99={np.quantile(e_abs,.99):.1f}um")

    print("=" * 70)
    print("ENDCAP: does the transformer make FastFit WORSE? (signed residual comparison)")
    # For tracks where FF is good (<25um), what does TR do?
    good_ff = endcap & (np.abs(e_ff) < 25)
    print(f"  endcap tracks with |FF err|<25um: {good_ff.sum():,} ({100*good_ff.mean():.1f}%)")
    print(f"    -> TR med err on these: {np.median(np.abs(e_tr[good_ff])):.1f}um (was FF med {np.median(np.abs(e_ff[good_ff])):.1f}um)")
    print(f"    -> TR makes them >100um worse: {100*(np.abs(e_tr[good_ff]) - np.abs(e_ff[good_ff]) > 100).mean():.1f}%")
    bad_ff = endcap & (np.abs(e_ff) >= 25)
    print(f"  endcap tracks with |FF err|>=25um: {bad_ff.sum():,} ({100*bad_ff.mean():.1f}%)")
    if bad_ff.sum():
        print(f"    -> TR med err on these: {np.median(np.abs(e_tr[bad_ff])):.1f}um (FF med {np.median(np.abs(e_ff[bad_ff])):.1f}um)")
        print(f"    -> TR improves them: {100*(np.abs(e_tr[bad_ff]) < np.abs(e_ff[bad_ff])).mean():.1f}%")

    print("=" * 70)
    print("ENDCAP vs BARREL: residual TARGET scale (what the net must predict)")
    resid = bundle.y_val.numpy()  # standardized residuals (training target)
    print(f"  resid_val stats (units of the training target, scaled):")
    for i, nm in enumerate(["c", "eta", "phi", "d0", "dz"]):
        print(f"    {nm:4s} endcap std={resid[endcap, i].std():.3f} barrel std={resid[barrel, i].std():.3f}")

    # physical d0 residual
    r_phys = (truth[:, 3] - fast[:, 3]) * 1e4
    print(f"  physical d0 residual (um): endcap std={r_phys[endcap].std():.1f} "
          f"barrel std={r_phys[barrel].std():.1f}")
    print(f"    endcap |resid| med={np.median(np.abs(r_phys[endcap])):.1f} p99={np.quantile(np.abs(r_phys[endcap]),.99):.1f}")
    print(f"    barrel |resid| med={np.median(np.abs(r_phys[barrel])):.1f} p99={np.quantile(np.abs(r_phys[barrel]),.99):.1f}")

    print("=" * 70)
    print("ENDCAP: transformer prediction of the residual (mu) vs actual residual")
    # tr_pred - fast = predicted residual (physical, canonical frame d0)
    pred_resid = (tr_pred.numpy()[:, 3] - fast[:, 3]) * 1e4
    for nm, m in [("barrel", barrel), ("endcap", endcap)]:
        r = np.corrcoef(pred_resid[m], r_phys[m])[0, 1]
        print(f"  {nm:10s} corr(pred_resid, true_resid) = {r:.3f}")
        # shrinkage: regression slope
        slope = np.polyfit(r_phys[m], pred_resid[m], 1)[0]
        print(f"  {nm:10s} slope pred~true = {slope:.3f}  (1.0 = perfect, <1 = shrinkage)")

    print("=" * 70)
    print("ENDCAP: sigma quality within band")
    sig_um = tr_sig[:, 3].numpy() * 1e4
    from scipy import stats as sps
    for nm, m in [("barrel", barrel), ("transition", trans), ("endcap", endcap)]:
        sp = sps.spearmanr(sig_um[m], np.abs(e_tr[m])).statistic
        print(f"  {nm:12s} sigma spearman = {sp:.3f}  (med sigma {np.median(sig_um[m]):.1f}um, med |err| {np.median(np.abs(e_tr[m])):.1f}um)")

    out = {
        "bands": {},
    }
    for nm, m in [("barrel", barrel), ("transition", trans), ("endcap", endcap)]:
        out["bands"][nm] = {
            "n": int(m.sum()),
            "ff_med": float(np.median(np.abs(e_ff[m]))),
            "tr_med": float(np.median(np.abs(e_tr[m]))),
            "tr_p99": float(np.quantile(np.abs(e_tr[m]), .99)),
            "tr_rmse": float(np.sqrt((e_tr[m] ** 2).mean())),
            "resid_std_um": float(r_phys[m].std()),
        }
    (HERE / "endcap_diag.json").write_text(json.dumps(out, indent=2))
    print("\nsaved endcap_diag.json")


if __name__ == "__main__":
    main()
