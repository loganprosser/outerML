"""Round 2: transformer vs part-3 MLP vs FastFit per band, binned slope analysis.

Run: ../../SimToRecoDL/venv/bin/python diagnose_endcap2.py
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
D0, PHI = 3, 2


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    bundle = load_bundle()

    cfg = TRConfig(d_model=64, n_layers=4, hetero=True, seed=42,
                   name="d64_L4_hetero_s42")
    model = build_model(cfg).to(device)
    ckpt = torch.load(RUNS / "d64_L4_hetero_s42" / "state.pt", map_location=device)
    model.load_state_dict(ckpt["final_state"])
    model.eval()
    tr_pred, tr_sig, _, _ = predict_split(model, bundle, device, "val")

    truth = bundle.truth_phys_val.numpy()
    fast = bundle.fast_val.numpy()
    ae = bundle.abs_eta_val

    # part-3 MLP residuals on the same val split (full-array row order)
    ref = np.load(HERE.parent / "xgb_study" / "data.npz")
    assert np.array_equal(ref["val_idx"], bundle.val_idx)
    nn_resid = ref["nn_resid"][bundle.val_idx]          # rotated-frame residual
    nn_pred_rot = ref["nn_pred_rot"][bundle.val_idx]    # rotated-frame prediction
    # sanity: nn_pred_rot should equal fast + nn_resid
    chk = np.abs(nn_pred_rot - (fast + nn_resid)).max()
    print(f"sanity |nn_pred_rot - (fast+nn_resid)| max = {chk:.2e}")

    e_ff = (fast[:, D0] - truth[:, D0]) * 1e4
    e_tr = (tr_pred.numpy()[:, D0] - truth[:, D0]) * 1e4
    e_nn = (nn_pred_rot[:, D0] - truth[:, D0]) * 1e4

    bands = {"barrel": ae < 0.9, "transition": (ae >= 0.9) & (ae < 2.2),
             "endcap": ae >= 2.2}

    print("=" * 78)
    print("D0 ERROR BY BAND: FastFit vs part-3 MLP vs transformer (um)")
    print(f"{'band':12s} {'n':>7s} {'FFmed':>7s} {'MLPmed':>7s} {'TRmed':>7s} {'FFp99':>7s} {'MLPp99':>7s} {'TRp99':>8s} {'MLPrmse':>8s} {'TRrmse':>8s}")
    summary = {}
    for nm, m in bands.items():
        row = dict(n=int(m.sum()),
                   ff_med=float(np.median(np.abs(e_ff[m]))),
                   nn_med=float(np.median(np.abs(e_nn[m]))),
                   tr_med=float(np.median(np.abs(e_tr[m]))),
                   nn_p99=float(np.quantile(np.abs(e_nn[m]), .99)),
                   tr_p99=float(np.quantile(np.abs(e_tr[m]), .99)),
                   nn_rmse=float(np.sqrt((e_nn[m] ** 2).mean())),
                   tr_rmse=float(np.sqrt((e_tr[m] ** 2).mean())))
        summary[nm] = row
        print(f"{nm:12s} {row['n']:>7,} {row['ff_med']:>7.1f} {row['nn_med']:>7.2f} "
              f"{row['tr_med']:>7.1f} {np.quantile(np.abs(e_ff[m]),.99):>7.1f} "
              f"{row['nn_p99']:>7.1f} {row['tr_p99']:>8.1f} {row['nn_rmse']:>8.2f} {row['tr_rmse']:>8.1f}")
    tot = np.ones_like(ae, dtype=bool)
    for nm, m in [("overall", tot)]:
        print(f"{nm:12s} {m.sum():>7,} {np.median(np.abs(e_ff[m])):>7.1f} {np.median(np.abs(e_nn[m])):>7.2f} "
              f"{np.median(np.abs(e_tr[m])):>7.1f} {np.quantile(np.abs(e_ff[m]),.99):>7.1f} "
              f"{np.quantile(np.abs(e_nn[m]),.99):>7.1f} {np.quantile(np.abs(e_tr[m]),.99):>8.1f} "
              f"{np.sqrt((e_nn[m]**2).mean()):>8.2f} {np.sqrt((e_tr[m]**2).mean()):>8.1f}")

    print("=" * 78)
    print("BINNED SLOPE: predicted residual vs true residual (d0, um)")
    print("(does the model track residuals of different sizes?)")
    r_phys = (truth[:, D0] - fast[:, D0]) * 1e4  # true residual the net must predict
    pred_tr = (tr_pred.numpy()[:, D0] - fast[:, D0]) * 1e4
    pred_nn = nn_resid[:, D0] * 1e4

    print(f"{'bin':>14s} {'n':>7s} {'true med':>8s} {'MLP pred med':>12s} {'TR pred med':>11s} {'MLP sh':>7s} {'TR sh':>7s}")
    edges = [0, 5, 10, 25, 50, 100, 200, 1e9]
    out_bins = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (np.abs(r_phys) >= lo) & (np.abs(r_phys) < hi)
        if m.sum() < 20:
            continue
        tm = np.median(r_phys[m])
        nnm = np.median(pred_nn[m])
        trm = np.median(pred_tr[m])
        # shrinkage factor: signed median ratio
        nn_sh = nnm / tm if tm != 0 else float("nan")
        tr_sh = trm / tm if tm != 0 else float("nan")
        out_bins[f"{lo}-{hi}"] = dict(n=int(m.sum()), true_med=float(tm),
                                      nn_med=float(nnm), tr_med=float(trm))
        print(f"[{lo:>5.0f},{hi:>6.0f}) {m.sum():>7,} {tm:>8.1f} {nnm:>12.1f} {trm:>11.1f} {nn_sh:>7.2f} {tr_sh:>7.2f}")

    print("=" * 78)
    print("SAME but ENDCAP ONLY")
    m_ec = ae >= 2.2
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = m_ec & (np.abs(r_phys) >= lo) & (np.abs(r_phys) < hi)
        if m.sum() < 10:
            continue
        tm = np.median(r_phys[m]); nnm = np.median(pred_nn[m]); trm = np.median(pred_tr[m])
        print(f"[{lo:>5.0f},{hi:>6.0f}) {m.sum():>7,} {tm:>8.1f} {nnm:>12.1f} {trm:>11.1f} {nnm/tm:>7.2f} {trm/tm:>7.2f}")

    print("=" * 78)
    print("TAIL: fraction of tracks the model makes WORSE than FastFit")
    for nm, m in list(bands.items()) + [("overall", tot)]:
        worsen_tr = (np.abs(e_tr[m]) > np.abs(e_ff[m])).mean()
        worsen_nn = (np.abs(e_nn[m]) > np.abs(e_ff[m])).mean()
        worsen_tr300 = (np.abs(e_tr[m]) - np.abs(e_ff[m]) > 300).mean()
        worsen_nn300 = (np.abs(e_nn[m]) - np.abs(e_ff[m]) > 300).mean()
        print(f"  {nm:12s} TR worse: {100*worsen_tr:.1f}%  MLP worse: {100*worsen_nn:.1f}%   "
              f"TR >300um worse: {100*worsen_tr300:.2f}%  MLP >300um worse: {100*worsen_nn300:.2f}%")

    summary["worsen"] = {}
    for nm, m in list(bands.items()) + [("overall", tot)]:
        summary["worsen"][nm] = dict(
            tr=float((np.abs(e_tr[m]) > np.abs(e_ff[m])).mean()),
            nn=float((np.abs(e_nn[m]) > np.abs(e_ff[m])).mean()),
            tr300=float((np.abs(e_tr[m]) - np.abs(e_ff[m]) > 300).mean()),
            nn300=float((np.abs(e_nn[m]) - np.abs(e_ff[m]) > 300).mean()))
    summary["bins"] = out_bins
    (HERE / "endcap_diag2.json").write_text(json.dumps(summary, indent=2))
    print("saved endcap_diag2.json")


if __name__ == "__main__":
    main()
