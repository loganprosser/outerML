"""Steps 1-2: strip-grid position histograms, per-class residual (cluster - simhit along the pitch axis) on TRAINING tracks, figures.
Run from reco-hitmodel with run.sh.  Writes class_table.json, figs/pos_in_pitch.png, figs/residual_by_parity.png, figs/sigma_by_class.png"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hmlib as M
import hmfit as HF
import models as MO

G, F = M.load_geo(), np.load(M.HERE / "hmfeat.npz")
F = dict(F)
tr = MO.train_mask(F)
ok = F["row"] >= 0
cl = MO.clean(F, tr)
cid = HF.class_id(F)
dx = F["dx"] * 1e4
NAMES = {0: "2S", 1: "PS-p (macro-pixel)", 2: "PS-s (strip)"}
GEOM = {0: "barrel flat", 1: "barrel tilted", 2: "endcap"}
s68 = lambda e: (np.percentile(e, 84.13) - np.percentile(e, 15.87)) / 2
os_ = __import__("os"); os_.makedirs(M.HERE / "figs", exist_ok=True); os_.chdir(M.HERE)

# ---- figure 1: position within the pitch (module strip coordinate), the Lorentz half-drift of the CPE removed -> strip centre / strip boundary
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
for a, (lab, m) in zip(ax, (("2S barrel", ok & (F["mtype"] == 0) & (F["sub"] == 5)), ("PS-p barrel", ok & (F["mtype"] == 1) & (F["sub"] == 5)), ("2S endcap", ok & (F["mtype"] == 0) & (F["sub"] == 4)))):
    a.hist(((F["frac"] + 0.25) % 1 - 0.25)[m], bins=200, range=(-0.25, 0.75), color="#999999", label="coordinate in the module frame")
    a.hist(((F["frac"] - F["shift"] + 0.25) % 1 - 0.25)[m], bins=200, range=(-0.25, 0.75), color="#0072B2", alpha=0.85, label="after subtracting the Lorentz half-drift")
    a.set(title=lab, xlabel="position in the pitch (0 boundary, 0.5 centre)", ylabel="clusters", yscale="log")
    a.grid(True, ls=":", alpha=0.5)
ax[0].legend(fontsize=8, frameon=False)
fig.savefig("figs/pos_in_pitch.png", dpi=150)
# phase per class (the Lorentz half-drift appears as the grid phase)
ph = {}
for t in (0, 1, 2):
    for sb in (5, 4):
        m = ok & (F["mtype"] == t) & (F["sub"] == sb)
        v = np.round(F["phase"][m], 3)
        u, c = np.unique(v, return_counts=True)
        ph[f"{NAMES[t]} {'barrel' if sb == 5 else 'endcap'}"] = {"modules": int(len(np.unique(F["row"][m]))), "phase (strips), most common": [float(x) for x in u[np.argsort(-c)][:3]], "share": [round(float(x) / c.sum(), 3) for x in np.sort(c)[::-1][:3]]}
print(json.dumps(ph, indent=1))

# ---- per-class table
tab = {}
f_, s1_, s2_ = MO.mix_table(F, HF.class_id)
for c in np.unique(cid[ok]):
    t, g, o = c // 9, (c // 3) % 3, c % 3
    m = cl & (cid == c)
    if m.sum() < 200:
        continue
    d = dx[m]
    st = float(np.median(F["pitchx"][m]) * 1e4 / 12 ** 0.5)
    tab[int(c)] = dict(kind=NAMES[t], geometry=GEOM[g], parity="odd (strip centre)" if o else "even (strip boundary)", hits=int(m.sum()),
                      share_of_class_pct=None, bias_um=float(d.mean()), s68_um=float(s68(d)), rms_um=float(d.std()), rms100_um=float(MO.rms100(d)),
                      stated_um=st, mix_f=float(f_[c]), mix_core_um=float(s1_[c] * 1e4), mix_tail_um=float(s2_[c] * 1e4),
                      frac_gt45=float((np.abs(d) > 45).mean()), frac_gt100=float((np.abs(d) > 100).mean()))
for c, v in tab.items():
    t, g = c // 9, (c // 3) % 3
    tot = sum(x["hits"] for k, x in tab.items() if k // 3 == c // 3)
    v["share_of_class_pct"] = round(100 * v["hits"] / tot, 1)
json.dump(tab, open("class_table.json", "w"), indent=1)
print(f"{'kind':20s}{'geometry':14s}{'parity':24s}{'hits':>8s}{'share%':>7s}{'bias':>6s}{'s68':>6s}{'rms':>6s}{'rms100':>7s}{'stated':>7s}  mixture f core tail")
for c, v in tab.items():
    print(f"{v['kind']:20s}{v['geometry']:14s}{v['parity']:24s}{v['hits']:8d}{v['share_of_class_pct']:7.1f}{v['bias_um']:6.1f}{v['s68_um']:6.1f}{v['rms_um']:6.1f}{v['rms100_um']:7.1f}{v['stated_um']:7.1f}  {v['mix_f']:.2f} {v['mix_core_um']:.1f} {v['mix_tail_um']:.1f}")

# ---- figure 2: residual distributions by parity
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained", sharey=False)
for a, (lab, m0) in zip(ax, (("2S barrel", (F["mtype"] == 0) & (F["sub"] == 5)), ("PS barrel (p and s)", (F["mtype"] > 0) & (F["sub"] == 5)),
                              ("2S endcap", (F["mtype"] == 0) & (F["sub"] == 4)), ("PS endcap (p and s)", (F["mtype"] > 0) & (F["sub"] == 4)))):
    for o, col, nm in ((0, "#D55E00", "even width (boundary)"), (1, "#0072B2", "odd width (centre)")):
        m = cl & m0 & (F["odd"] == o)
        a.hist(dx[m], bins=np.arange(-100, 101, 2.5), histtype="step", lw=2, color=col, density=True, label=f"{nm}: s68 {s68(dx[m]):.1f} um, rms100 {MO.rms100(dx[m]):.1f} um")
    st = np.median(F["pitchx"][cl & m0]) * 1e4 / 12 ** 0.5
    a.axvspan(-st, st, color="0.9", zorder=0, label=f"stated +-sigma = {st:.1f} um")
    a.set(title=lab, xlabel="cluster - simhit along the pitch axis [um]", ylabel="density [1/um]")
    a.legend(fontsize=6.5, frameon=False, loc="upper right")
fig.savefig("figs/residual_by_parity.png", dpi=150)
