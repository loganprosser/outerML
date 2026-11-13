"""verify-nn step 1 (own code): alignment, failed fits, independent fit errors from raw params + truth, split disjointness."""
import numpy as np, json
B = "/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/"
R = B + "reco/"
TE = np.load(R + "reco-nn/test_errors.npz")
BV = np.load(R + "best_vs_sim_reco.npz")
IM = np.load(R + "reco-hitmodel/index_map.npz")
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
s68 = lambda x: 0.5 * (np.percentile(x, 84.13) - np.percentile(x, 15.87))
for s in ("test_disp", "test_prompt"):
    d = dict(np.load(B + f"fpga-config/data_reco/{s}.npz"))
    ds = np.load(R + f"reco-nn/ds/{s}.npz"); ft = np.load(R + f"reco-nn/feat/{s}.npz")
    print(s, "n", len(d["pt"]), "ds n", len(ds["pt"]), "ok false", int((~ds["ok"]).sum()), "nan params", int(np.isnan(ft["out"][:, :5]).any(1).sum()))
    print("  feat rows == arange:", np.array_equal(ft["rows"], np.arange(len(d["pt"]))), " kept == index_map track:", np.array_equal(ft["kept"], IM[f"{s}_track"]))
    for c in ("pt", "eta", "c_t", "d0", "z0"):
        a = BV[f"{s}|truth|{c}"]
        print(f"  {c}: te==bv {np.array_equal(TE[f'truth_{s}|{c}'], a)}  data_reco==bv {np.array_equal(d[c], a)}", end="")
    print("\n  eta min", float(d["eta"].min()), "(abs?)  mirrored rows", int(IM[f"{s}_mirror"].sum()), "delta nonzero", int((IM[f"{s}_delta"] != 0).sum()))
    # independent errors from fitted parameters (c, eta, phi, d0 cm, z0 cm) and truth
    p = ft["out"][:, :5]
    mine = dict(d0=1e4 * (p[:, 3] - d["d0"]), z0=1e4 * (p[:, 4] - d["z0"]), phi=1e3 * wrap(p[:, 2] - d["phi_t"]),
                pt=100 * (np.abs(d["c_t"] / p[:, 0]) - 1), eta=1e4 * (p[:, 1] - d["eta_t"]))
    for i, t in enumerate(("d0", "z0", "phi", "pt", "eta")):
        e = ds["e"][:, i]
        print(f"  {t}: max|mine - ds.e| {np.abs(mine[t]-e).max():.3g}  max|ds.e - te.fit_nolut| {np.abs(e - TE[f'fit_nolut|{t}']).max():.3g}  s68 mine {s68(mine[t]):.4g}")
# split disjointness by distinct track
tr = set(np.unique(IM["train_disp_track"])); ho = set(np.unique(IM["hold_disp_track"])); te = set(np.unique(IM["test_disp_track"]))
print("distinct tracks train/hold/test", len(tr), len(ho), len(te), "overlaps tr&te", len(tr & te), "tr&ho", len(tr & ho), "ho&te", len(ho & te))
print("test_prompt tracks == test_disp tracks:", np.array_equal(IM["test_prompt_track"], IM["test_disp_track"]))
ft = np.load(R + "reco-nn/feat/train_disp.npz")
print("NN train rows", len(ft["kept"]), "distinct", len(np.unique(ft["kept"])), "failed", int(np.isnan(ft["out"][:, 0]).sum()), "rows/distinct", len(ft["kept"]) / len(np.unique(ft["kept"])))
print("NN train tracks in test:", len(set(np.unique(ft["kept"])) & te))
ds = np.load(R + "reco-nn/ds/hold_disp.npz"); print("hold rows", len(ds["pt"]), "failed", int((~ds["ok"]).sum()))
# event-level overlap (back-to-back pairs share a vertex)
H = np.load(R + "reco-hitmodel/hitfeat_tracks.npz")
ki = H["keep_index"]
hm = np.load(R + "reco-improve/hits_mu.npz")
print("hits_mu keys", list(hm.keys()))
