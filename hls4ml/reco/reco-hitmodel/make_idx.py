"""track index sets: kept-array index (hits_mu.npz rows with >= 3 lower clusters) of test / train(fit) / hold tracks, and the dataset row maps"""
import os, sys
os.environ.setdefault("FC_DATA", "data_reco")
import numpy as np
import fitlib  # noqa (reco-improve on path)
import fits as FT
import run_fits as RF
hs = FT.hs
snn = FT.D.module("snn_train", RF.HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
_, _, va, _ = snn.load("direct", "ff_only", cols=[3])
sp = np.load(hs.OUT / "split.npz")
H = np.load(RF.HERE / "hits_mu.npz")
keep = (~np.isnan(H["cand"][:, 0, :, 0, 0])).sum(1) >= 3
kept_to_all = np.flatnonzero(keep)
fc = RF.FC if hasattr(RF, "FC") else None
D = {k: np.load(RF.HERE.parents[1] / "fpga-config" / "data_reco" / f"{k}.npz")["pt"].shape[0] for k in ("test_prompt", "test_disp", "hold_disp", "train_disp")}
print("K", hs.K, "test", len(va), "fit", len(sp["fit"]), "hold", len(sp["hold"]), "kept", keep.sum(), "dataset rows", D)
np.savez("idx.npz", test=va, fit=sp["fit"], hold=sp["hold"], K=hs.K, kept_to_all=kept_to_all)
print("test/fit/hold overlap", len(set(va)&set(sp["fit"])), len(set(va)&set(sp["hold"])), len(set(sp["fit"])&set(sp["hold"])))
