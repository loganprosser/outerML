"""Step 7: per-hit features for the next agent (an NN), in a compact form: one record per DISTINCT muon track and slot (the 32 displaced copies of a training track
share their clusters), plus an explicit index map from every row of the fpga-config/data_reco datasets to its track record.
  hitfeat_tracks.npz   arrays [Nk, 2 sensors, 6 slots, K=4 candidates] (NaN / -1 where there is no candidate); Nk = 60,634 tracks with >= 3 lower clusters = the
                       kept rows of reco-improve/hits_mu.npz (keep_index = the row in hits_mu.npz)
  index_map.npz        for each dataset test_prompt, test_disp, hold_disp, train_disp: <name>_track [N] -> index into hitfeat_tracks, <name>_mirror [N] (z -> -z),
                       <name>_delta [N] (d0 displacement in cm, the copy's re-propagation; 0 for test_prompt)
usage (run.sh): export_features.py <model>      model = the class-error model whose sigma is stored (e.g. cls+fpga)"""
import sys
import numpy as np
import hmfit as HF
import models
import fits as FT

HERE = HF.HERE


def main(model):
    H, F = HF.load_all()
    Hm, _ = models.apply(model, H, F)
    ok = F["row"] >= 0
    r = np.where(ok, F["row"], 0)
    s_st, _ = HF.stated_sx(np.nan_to_num(H["cov"]).astype(np.float64), r)
    s_new, _ = HF.stated_sx(np.nan_to_num(Hm["cov"]).astype(np.float64), r)
    geom = np.where(F["sub"] == 4, 2, ((np.abs(HF.G["rzz"][r]) > 0.01) & (F["sub"] == 5)).astype(int))
    nan = lambda a: np.where(ok, a, np.nan).astype(np.float32)
    i8 = lambda a: np.where(ok, a, -1).astype(np.int16)
    up = np.broadcast_to(np.arange(2)[None, :, None, None] == 1, ok.shape)
    known = np.where(up, F["bendexact"][:, None, :, None] if "bendexact" in F else False, True)
    np.savez_compressed(HERE / "hitfeat_tracks.npz", keep_index=F["keep_index"], detId=np.where(ok, F["detId"], -1).astype(np.int64),
                        module_kind=i8(F["mtype"]), geometry=i8(geom), subdet=i8(F["sub"]), layer=i8(F["layer"]), side=i8(F["side"]), rod=i8(F["rod"]), ring=i8(F["ring"]),
                        sensor=np.broadcast_to(np.arange(2)[None, :, None, None], ok.shape).astype(np.int8), width_parity_odd=i8(F["odd"]),
                        parity_known_to_fpga=(known & ok), pos_in_pitch=nan(F["frac"]), lx_cm=nan(F["lx"]), ly_cm=nan(F["ly"]), tan_x=nan(F["tan_x"]), tan_y=nan(F["tan_y"]),
                        sigma_stated_um=nan(1e4 * s_st), sigma_class_um=nan(1e4 * s_new), ncand=np.broadcast_to(F["ncand"][..., None], ok.shape).astype(np.int8),
                        merged=F["merged"], dx_truth_um=nan(1e4 * F["dx"]))  # dx_truth: cluster - simhit along the pitch axis: TRAINING / diagnosis only
    I = np.load(HERE / "idx.npz")
    kept_pos = {int(k): i for i, k in enumerate(F["keep_index"])}  # idx.npz holds indices into the kept array already
    J = FT.D.jobs()
    out = {}
    for name, idx in (("test_prompt", I["test"]), ("test_disp", I["test"]), ("hold_disp", I["hold"]), ("train_disp", np.tile(I["fit"], FT.hs.K))):
        _, _, delta, mirror, _, _ = J[name]
        out[f"{name}_track"], out[f"{name}_mirror"], out[f"{name}_delta"] = idx.astype(np.int32), np.asarray(mirror, bool), np.asarray(delta, np.float64)
        assert len(idx) == len(delta)
    np.savez_compressed(HERE / "index_map.npz", **out)
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main(sys.argv[1])
