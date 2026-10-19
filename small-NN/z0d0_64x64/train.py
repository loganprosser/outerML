"""64x64 net predicting only d0 and z0 (pca_dxy, pca_dz).

Same data, split (rng 42, 80/20), standardization and recipe (Adam 1e-3,
cosine to 1e-5, batch 256, 750 epochs, final-epoch weights) as runs_full /
ablate_heads.py. Variants:
  target  resid : both targets are truth - FastFit (the published recipe)
          direct: d0 target is truth d0 itself (FastFit d0 stays an input);
                  z0 stays a FastFit residual
  loss    nll   : heteroscedastic Gaussian NLL (gives a sigma head)
          mse   : mean-only

Run (torch venv), from small-NN/:
  ../../SimToRecoDL/venv/bin/python z0d0_64x64/train.py --target direct --loss mse --seeds 42 1337 2024
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ablate_heads import subset_bundle  # noqa: E402
from pipeline import (D0_INDEX, TARGET_COLS, HeteroTrackNet, build_hit_groups, count_params,  # noqa: E402
                      rotate_hit_xy_features, rotate_phi_column, set_seed, wrap_angle_np)
from pipeline_full import prepare_full_arrays  # noqa: E402
from run_full_study import CACHE, CSV  # noqa: E402

DZ_INDEX = 4
COLS = [D0_INDEX, DZ_INDEX]
NAMES = ("c", "eta", "phi", "d0", "z0")  # TARGET_COLS order
PHI = TARGET_COLS.index("pca_phi")
BANDS = {"overall": (0.0, 4.0), "barrel": (0.0, 0.9), "transition": (0.9, 2.2), "endcap": (2.2, 2.8)}

# Input columns of x_full: hit k (1 = innermost) at 5(k-1)+{x,y,z,r,mask}; FastFit c,eta,phi,d0,z0 at 30..34.
HIT = lambda k, f: 5 * (k - 1) + "xyzrm".index(f)
FF = dict(c=30, eta=31, phi=32, d0=33, z0=34)
ALL = list(range(35))
from trackfeat import COLS as TF_COLS  # noqa: E402
INPUT_SETS = {
    "all": ALL,
    "no_r": [i for i in ALL if i not in [HIT(k, "r") for k in range(1, 7)]],
    "no_mask": [i for i in ALL if i not in [HIT(k, "m") for k in range(1, 7)]],
    "no_ff_c_eta": [i for i in ALL if i not in (FF["c"], FF["eta"])],
    "hits_only": list(range(30)),
    "ff_only": list(range(30, 35)),
    "ff_no_phi": [FF["c"], FF["eta"], FF["d0"], FF["z0"]],
    "ff_c_d0_z0": [FF["c"], FF["d0"], FF["z0"]],
    "ff_d0_z0": [FF["d0"], FF["z0"]],
    "inner3_ff": list(range(15)) + list(range(30, 35)),
    "outer3_ff": list(range(15, 30)) + list(range(30, 35)),
    # FastFit + hit-derived features (hitfeat.py, appended as x_full columns 35..47)
    "ff_hitfeat": list(range(30, 48)),
    "ff_res": list(range(30, 41)) + [47],  # + per-hit circle residuals, n_hits
    "ff_sub": list(range(30, 35)) + list(range(41, 48)),  # + 3-hit sub-fit d0/c, n_hits
    # ff_hitfeat + one trackfeat.py group (columns 48..86)
    **{f"hf_{g}": list(range(30, 48)) + c for g, c in TF_COLS.items()},
    "hf_fitq_zres": list(range(30, 48)) + TF_COLS["fitq"] + TF_COLS["zres"],
    "hf_all": list(range(30, 48)) + [c for v in TF_COLS.values() for c in v],
    "ff_kernel": list(range(30, 35)) + TF_COLS["kernel"],
    "hf_clean": list(range(30, 48)) + [c for g, v in TF_COLS.items() if g != "geom" for c in v],  # all but the radii
    # 18 hit xyz + FastFit phi, d0, z0 = 21 inputs
    "lean": [HIT(k, f) for k in range(1, 7) for f in "xyz"] + [FF["phi"], FF["d0"], FF["z0"]],
}


def reframe(arrays, frame):
    """Re-rotate hit x,y and FastFit phi from the canonical (first-hit phi) frame.
    nonant: rotate by the nearest multiple of 40 deg, i.e. what a board sees in its
    local phi-sector frame (a constant per board, free on the FPGA). Sector centres at
    k*40 deg, as in CMSSW TTTrack_TrackWord::localPhi (deltaPhi(phi, sector*sectorWidth)).
    global: no rotation at all."""
    if frame == "canonical":
        return arrays
    theta_c = arrays["rotation_angles"]
    sector = 2 * np.pi / 9
    theta = np.round(theta_c / sector) * sector if frame == "nonant" else np.zeros_like(theta_c)
    delta = (theta - theta_c).astype(np.float32)
    x = arrays["x_full"]
    x = np.concatenate([rotate_hit_xy_features(x[:, :30], build_hit_groups(), delta),
                        rotate_phi_column(x[:, 30:], delta)], axis=1)
    return dict(arrays, x_full=x)


def load(target: str, inputs="all", frame="canonical", band="overall", cols=COLS, displace=0.0):
    arrays = prepare_full_arrays(CSV, cache_path=CACHE)
    if max(INPUT_SETS[inputs]) >= 35:
        from hitfeat import load_features
        arrays["x_full"] = np.concatenate([arrays["x_full"], load_features(CSV, arrays["n_used"])], axis=1)
    if displace:  # every track shifted to a flat d0 prior of +-displace um (displace.py)
        from displace import displace as shift
        arrays = shift(arrays, displace)
        if arrays["x_full"].shape[1] > 35:  # sub-fit d0s (hitfeat columns 41, 43, 45, in um) move with the track
            arrays["x_full"][:, [41, 43, 45]] += arrays["delta_um"][:, None].astype(np.float32)
    assert not (displace and set(TF_COLS["geom"]) & set(INPUT_SETS[inputs])), "hit radii leak the synthetic shift (trackfeat.py)"
    if max(INPUT_SETS[inputs]) >= 48:  # trackfeat.py, recomputed from the shifted hits for a displaced copy
        from trackfeat import load_features as track_features
        f = track_features(CSV, arrays, arrays["delta_um"] * 1e-4 if displace else None)
        arrays["x_full"] = np.concatenate([arrays["x_full"], f], axis=1)
    arrays = reframe(arrays, frame)
    arrays["x_full"] = arrays["x_full"][:, INPUT_SETS[inputs]]
    n = arrays["n_used"]
    perm = np.random.default_rng(42).permutation(n)
    val_pool, train_pool = np.sort(perm[:int(n * 0.2)]), np.sort(perm[int(n * 0.2):])
    lo, hi = BANDS[band]
    in_band = (arrays["abs_eta"] >= lo) & (arrays["abs_eta"] < hi)
    val_pool, train_pool = val_pool[in_band[val_pool]], train_pool[in_band[train_pool]]
    if target == "direct":
        # pred = fast_fit + resid, so zeroing FastFit d0 here makes the net predict truth d0.
        # x_full (the inputs) already holds FastFit d0 and is untouched.
        arrays = dict(arrays, residual=arrays["residual"].copy(), fast_fit=arrays["fast_fit"].copy())
        arrays["residual"][:, D0_INDEX] = arrays["y_truth"][:, D0_INDEX]
        arrays["fast_fit"][:, D0_INDEX] = 0.0
    elif target == "ff_d0":
        # "can a net learn the circle fit?": the d0 target is FastFit's own d0 (also used as the truth when scoring)
        arrays = dict(arrays, residual=arrays["residual"].copy(), fast_fit=arrays["fast_fit"].copy(),
                      y_truth=arrays["y_truth"].copy())
        arrays["residual"][:, D0_INDEX] = arrays["fast_fit"][:, D0_INDEX]
        arrays["y_truth"][:, D0_INDEX] = arrays["fast_fit"][:, D0_INDEX]
        arrays["fast_fit"][:, D0_INDEX] = 0.0
    return arrays, train_pool, val_pool, subset_bundle(arrays, train_pool, val_pool, cols)


class SplitNet(torch.nn.Module):
    """One independent HeteroTrackNet per output. In a shared net the NLL weights each output
    by its predicted precision; z0 (barrel error ~15 um on a ~1 cm target scale) then takes
    all the capacity of a small backbone and the d0 head collapses to the mean."""

    def __init__(self, n_in, hidden, n_out):
        super().__init__()
        self.nets = torch.nn.ModuleList(HeteroTrackNet(n_in, hidden, output_dim=1) for _ in range(n_out))

    def forward(self, x):
        mu, logvar = zip(*(net(x) for net in self.nets))
        return torch.cat(mu, 1), torch.cat(logvar, 1)


def train(bundle, hidden, loss_type, seed, epochs, device, split=False):
    set_seed(seed)
    net = SplitNet if split else lambda n, h, k: HeteroTrackNet(n, h, output_dim=k)
    model = net(bundle.x_train.shape[1], hidden, bundle.y_train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    x_tr, y_tr = bundle.x_train.to(device), bundle.y_train.to(device)

    def loss_fn(xb, yb):
        mu, logvar = model(xb)
        if loss_type == "mse":
            return ((yb - mu) ** 2).mean()
        logvar = torch.clamp(logvar, -10.0, 10.0)
        return 0.5 * (logvar + (yb - mu) ** 2 * torch.exp(-logvar)).mean()

    gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(x_tr.shape[0], generator=gen, device=device)
        for start in range(0, x_tr.shape[0], 256):
            idx = perm[start:start + 256]
            opt.zero_grad()
            loss_fn(x_tr[idx], y_tr[idx]).backward()
            opt.step()
        sched.step()
    return model.cpu().eval()


def evaluate(model, bundle, arrays, val_pool, loss_type, cols=COLS):
    with torch.no_grad():
        mu, logvar = model(bundle.x_val)
    y_mean, y_std = torch.tensor(bundle.y_mean), torch.tensor(bundle.y_std)
    pred = (bundle.fast_val + mu * y_std + y_mean).numpy()
    truth = arrays["y_truth"][val_pool][:, cols]  # canonical frame, same as pred (only phi differs from raw)
    err = pred - truth
    if PHI in cols:
        err[:, cols.index(PHI)] = wrap_angle_np(err[:, cols.index(PHI)])
    err_um = err * 1e4  # um for d0/z0; 1e-4 native units for c, eta, phi
    sigma_um = (torch.exp(0.5 * logvar) * y_std).numpy() * 1e4
    abs_eta = arrays["abs_eta"][val_pool]

    out = {}
    for band, (lo, hi) in BANDS.items():
        m = (abs_eta >= lo) & (abs_eta < hi)
        if not m.any():  # band-only runs have no tracks in the other bands
            continue
        row = {"n": int(m.sum())}
        for i, nm in enumerate(NAMES[c] for c in cols):
            e = err_um[m, i]
            row[f"{nm}_rmse"] = float(np.sqrt(np.mean(e**2)))
            row[f"{nm}_mae"] = float(np.mean(np.abs(e)))
            row[f"{nm}_med"] = float(np.median(np.abs(e)))
            row[f"{nm}_p99"] = float(np.percentile(np.abs(e), 99))
            row[f"{nm}_r"] = float(np.corrcoef(pred[m, i], truth[m, i])[0, 1])
        out[band] = row
    if cols != COLS:
        return out, pred, sigma_um
    out["overall"]["d0_n_gt100um"] = int((np.abs(err_um[:, 0]) > 100).sum())
    out["overall"]["z0_n_gt2mm"] = int((np.abs(err_um[:, 1]) > 2000).sum())
    if loss_type == "nll":
        keep = sigma_um[:, 0] <= 25.0
        out["overall"]["d0_gate_flag_pct"] = float(100 * (~keep).mean())
        out["overall"]["d0_rmse_gated"] = float(np.sqrt(np.mean(err_um[keep, 0] ** 2)))
    return out, pred, sigma_um


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("resid", "direct", "ff_d0"), required=True)
    ap.add_argument("--loss", choices=("nll", "mse"), required=True)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2024])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=750)
    ap.add_argument("--inputs", choices=tuple(INPUT_SETS), default="all")
    ap.add_argument("--frame", choices=("canonical", "nonant", "global"), default="canonical")
    ap.add_argument("--band", choices=tuple(BANDS), default="overall", help="train/eval on one |eta| band only")
    ap.add_argument("--split", action="store_true", help="separate d0 and z0 nets (no shared weights)")
    ap.add_argument("--displace", type=float, default=0.0, help="shift every track's d0 by U(-W, W) um (flat prior)")
    ap.add_argument("--params", nargs="+", choices=NAMES, default=["d0", "z0"], help="outputs; d0 is direct, the rest FastFit residuals")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)  # 1: many small runs go in parallel on CPU
    device = torch.device(args.device)
    cols = [NAMES.index(p) for p in args.params]
    arrays, train_pool, val_pool, bundle = load(args.target, args.inputs, args.frame, args.band, cols, args.displace)
    arch = "x".join(map(str, args.hidden))
    tag = "".join(f"_{v}" for v, d in ((args.inputs, "all"), (args.frame, "canonical"), (args.band, "overall")) if v != d)
    tag += "_split" if args.split else ""
    tag += "" if cols == COLS else "_" + "-".join(args.params)
    tag += f"_disp{args.displace:g}" if args.displace else ""
    for seed in args.seeds:
        name = f"{args.loss}_{args.target}_{arch}{tag}_seed{seed}"
        t0 = time.time()
        model = train(bundle, args.hidden, args.loss, seed, args.epochs, device, args.split)
        metrics, pred, sigma = evaluate(model, bundle, arrays, val_pool, args.loss, cols)
        metrics.update(name=name, n_params=count_params(model), seconds=time.time() - t0,
                       arch=arch, inputs=args.inputs, n_inputs=bundle.x_train.shape[1],
                       frame=args.frame, band=args.band, split=args.split, params=args.params, displace=args.displace, seed=seed, target=args.target, loss=args.loss,
                       x_mean=bundle.x_mean.tolist(), x_std=bundle.x_std.tolist(),
                       y_mean=bundle.y_mean.tolist(), y_std=bundle.y_std.tolist())
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / f"{name}.json").write_text(json.dumps(metrics, indent=1))
        torch.save(model.state_dict(), HERE / "results" / f"{name}.pt")
        np.savez_compressed(HERE / "results" / f"{name}_val.npz", val_idx=val_pool,
                            pred_um=pred * 1e4, sigma_um=sigma)
        o = metrics["overall"]
        print(f"{name}: " + " | ".join(f"{p} rmse {o[p + '_rmse']:.3g} med {o[p + '_med']:.3g}" for p in args.params)
              + f" | {metrics['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
