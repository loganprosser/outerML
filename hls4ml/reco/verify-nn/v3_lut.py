"""verify-nn step 3 (own code): rebuild the fit + LUT baseline from the 48k training-row class-error fits, own LUT; train/test disjointness of the LUT rows."""
import numpy as np
B = "/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/"
R = B + "reco/"
T5 = ("d0", "z0", "phi", "pt", "eta")
SMP = dict(d0="test_disp", z0="test_prompt", phi="test_disp", pt="test_disp", eta="test_disp")
s68 = lambda x: 0.5 * (np.percentile(x, 84.13) - np.percentile(x, 15.87))
w = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
IM = np.load(R + "reco-hitmodel/index_map.npz")
def errs(out, d):
    p = out[:, :5]
    return dict(d0=1e4 * (p[:, 3] - d["d0"]), z0=1e4 * (p[:, 4] - d["z0"]),
                phi=1e-3 * (out[:, 7] - 1e6 * w(d["phi_t"] - d["X"][:, 2])),   # phi via the stored FastFit offset (frame of the refit not stored)
                pt=100 * (np.abs(d["c_t"] / p[:, 0]) - 1), eta=1e4 * (p[:, 1] - d["eta_t"]))
ftr = np.load(R + "reco-hitmodel/fits_hm/cls+fpga_train_disp.npz")
V = list(ftr["variants"]); v = V.index("R2 chosen")
rows = ftr["rows"]
z = np.load(B + "fpga-config/data_reco/train_disp.npz")
dtr = {k: z[k][rows] for k in ("d0", "z0", "c_t", "eta_t", "phi_t", "X")}
otr = ftr["out"][:, v]
etr = errs(otr, dtr)
mir = IM["train_disp_mirror"][rows]
trk = IM["train_disp_track"][rows]
print("LUT rows", len(rows), "distinct tracks", len(np.unique(trk)), "overlap with test tracks", len(set(trk) & set(IM["test_disp_track"])), "failed", int(np.isnan(otr[:, 0]).sum()))
def lutkey(p, edges):
    return (p[:, 0] > 0) * 1000 + np.minimum(np.abs(p[:, 1]) // 0.2, 13).astype(int) * 10 + np.searchsorted(edges, np.abs(p[:, 0]))
TE = np.load(R + "reco-nn/test_errors.npz")
for t in T5:
    s = SMP[t]
    fte = np.load(R + f"reco-hitmodel/fits_hm/cls+fpga_{s}.npz"); ote = fte["out"][:, v]
    dte = dict(np.load(B + f"fpga-config/data_reco/{s}.npz"))
    ete = errs(ote, dte)[t]
    use = ~mir if t == "z0" else np.ones(len(mir), bool)
    ok = use & np.isfinite(etr[t])
    edges = np.quantile(np.abs(otr[ok, 0]), np.linspace(0, 1, 9)[1:-1])
    ktr, kte = lutkey(otr[ok, :5], edges), lutkey(ote[:, :5], edges)
    med = {k: np.median(etr[t][ok][ktr == k]) for k in np.unique(ktr)}
    m = np.array([med.get(k, 0.0) for k in kte])
    corr = 100 * ((1 + ete / 100) / (1 + m / 100) - 1) if t == "pt" else ete - m
    ref = TE[f"fit_lut|{t}"]
    print(f"{t}: own fit+LUT s68 {s68(corr):.4g}  theirs {s68(ref):.4g}  max|diff| {np.abs(corr-ref).max():.3g}  no-LUT {s68(ete):.4g}  test keys missing from LUT {int(sum(k not in med for k in kte))}")
