"""Own recompute of the hit-level claims: parity from cluster position + geometry only (no simhit), grid phase vs drift formula, class shares,
clean-hit residual widths (training tracks), merged / multi-cluster rates. Reads hits_mu.npz, geo_mu.npz, geo_dump.txt, idx.npz; compares to hmfeat.npz."""
import json
import numpy as np
B = "/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco"
H = np.load(f"{B}/reco-improve/hits_mu.npz")
geo = np.load(f"{B}/l1-vs-offline/emulate/geo_mu.npz")["geo"]
A = np.loadtxt(f"{B}/reco-hitmodel/geo_dump.txt", comments="#")
det_g, pos, rot = A[:, 0].astype(np.int64), A[:, 2:5], A[:, 5:14].reshape(-1, 3, 3)
nrows, ncols, pitch, thick, lx0 = A[:, 14], A[:, 15], A[:, 16], A[:, 18], A[:, 21]
print("lx0 == -nrows*pitch/2 for all modules:", np.allclose(lx0, -nrows * pitch / 2, atol=1e-5))
keep = (~np.isnan(H["cand"][:, 0, :, 0, 0])).sum(1) >= 3
cand, sim, ncand, merged, geo = H["cand"][keep], H["sim"][keep], H["ncand"][keep], H["merged"][keep], geo[keep]
ok = ~np.isnan(cand[..., 0])
order = np.argsort(det_g)
det = geo[..., 0].astype(np.int64)
row = np.full(det.shape, -1)
row[ok] = order[np.searchsorted(det_g[order], det[ok])]
assert (det_g[row[ok]] == det[ok]).all()
r = row[ok]
loc = np.einsum("nij,nj->ni", rot[r], cand[ok] - pos[r])
print("hit local z: max |z| cm", np.abs(loc[:, 2]).max())
mx = (loc[:, 0] - lx0[r]) / pitch[r]
frac = mx % 1
shift = 0.07 * 3.8 * rot[r][:, 1, 2] * thick[r] / (2 * pitch[r])  # local B along strip axis (local y . z_hat)
d = (frac - shift) % 1
dist_grid = np.minimum(d % 0.5, 0.5 - d % 0.5)
print("|distance to predicted half-strip grid| (pitches): median %.2e, max %.4f, frac > 0.02: %.2e" % (np.median(dist_grid), dist_grid.max(), (dist_grid > 0.02).mean()))
odd = ((d > 0.25) & (d < 0.75)).astype(int)
F = np.load(f"{B}/reco-hitmodel/hmfeat.npz")
print("my parity == hmfeat odd:", (F["odd"][ok] == odd).mean(), "n", ok.sum())
kind = np.where(nrows[r] == 1016, "2S", np.where(ncols[r] == 32, "PSp", "PSs"))
sub = geo[..., 1][ok]
tilt = (np.abs(rot[r][:, 2, 2]) > 0.01) & (sub == 5)
grp = np.where(sub == 4, "endcap", np.where(tilt, "tilted", "flat"))
# where the frac spikes sit for barrel flat 2S
m2 = (kind == "2S") & (grp == "flat")
h, e = np.histogram(frac[m2], bins=100, range=(0, 1))
print("barrel flat 2S frac spikes at", e[np.argsort(h)[-2:]], "shift median", np.median(shift[m2]))
# training clean hits, residual along local x
I = np.load(f"{B}/reco-hitmodel/idx.npz")
trk = np.zeros(len(cand), bool); trk[I["fit"]] = True
tid = np.nonzero(ok)[0]
s_loc = np.einsum("nij,nj->ni", rot[r], np.broadcast_to(sim[:, :, :, None, :], cand.shape)[ok] - pos[r])
dx = 1e4 * (loc[:, 0] - s_loc[:, 0])
nc = np.broadcast_to(ncand[..., None], ok.shape)[ok]
clean = trk[tid] & (nc == 1) & ~merged[ok] & np.isfinite(dx)
rms100 = lambda v: float(np.sqrt(np.mean(v[np.abs(v) < 100] ** 2)))
s68 = lambda v: float((np.percentile(v, 84.13) - np.percentile(v, 15.87)) / 2)
out = {}
for gk, gname in ((("2S", "flat"), "2S barrel flat"), (("PSs", "tilted"), "PS barrel tilted (s)"), (("PSp", "tilted"), "PS barrel tilted (p)"),
                  (("2S", "endcap"), "2S endcap"), (("PSs", "endcap"), "PS endcap (s)"), (("PSp", "endcap"), "PS endcap (p)"), (("PSs", "flat"), "PS flat (s)"), (("PSp", "flat"), "PS flat (p)")):
    base = clean & (kind == gk[0]) & (grp == gk[1])
    res = {}
    for par in (0, 1):
        m = base & (odd == par)
        v = dx[m]
        res["odd" if par else "even"] = dict(n=int(m.sum()), share=float(m.sum() / max(base.sum(), 1)), rms100=rms100(v), s68=s68(v), mean=float(v[np.abs(v) < 100].mean()))
    out[gname] = res
    print(gname, {p: {q: round(x, 3) for q, x in v.items()} for p, v in res.items()})
# all-hit parity shares (not only clean training)
for gk in (("2S", "flat"), ("2S", "endcap"), ("PSs", "endcap"), ("PSs", "tilted"), ("PSp", "tilted")):
    m = (kind == gk[0]) & (grp == gk[1])
    print("all hits", gk, "odd share %.3f" % odd[m].mean())
# merged / multi-cluster rates
slot = ~np.isnan(cand[..., 0, 0])
print("slots with a cluster:", slot.sum(), "| ncand>1 share %.4f" % (ncand[slot] > 1).mean(), "| ncand>=5 share %.5f" % (ncand[slot] >= 5).mean(),
      "| candidates flagged merged %.4f" % merged[ok].mean(), "| clean share of candidates %.4f" % ((nc == 1) & ~merged[ok]).mean())
print("ncand distribution", dict(zip(*np.unique(ncand[slot], return_counts=True))))
# lower-upper residual correlation, clean training hits, same slot
both = clean.copy()
D = np.full(ok.shape, np.nan); D[ok] = np.where(clean, dx, np.nan)
a, b = D[:, 0, :, 0], D[:, 1, :, 0]
m = np.isfinite(a) & np.isfinite(b) & (np.abs(a) < 100) & (np.abs(b) < 100)
print("lower/upper residual corr (clean, |dx|<100):", np.corrcoef(a[m], b[m])[0, 1], "n", m.sum())
json.dump(out, open("v_hits.json", "w"), indent=1)
