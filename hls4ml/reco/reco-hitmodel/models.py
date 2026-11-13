"""Hit-error models: name -> function (H, F) -> modified hits.  Parameters come from TRAINING tracks only (idx.npz 'fit')."""
import json
from pathlib import Path
import numpy as np
import hmfit as HF

HERE = Path(__file__).resolve().parent
UM = 1e-4


def train_mask(F):
    I = np.load(HERE / "idx.npz")
    tr = np.zeros(len(F["row"]), bool)
    tr[I["fit"]] = True
    return tr


def clean(F, tr):
    nc = np.broadcast_to(F["ncand"][..., None], F["row"].shape)
    return (F["row"] >= 0) & tr[:, None, None, None] & (nc == 1) & (~F["merged"]) & np.isfinite(F["dx"])


def class_table(F, key, stat):
    """per class: stat(dx_um of clean training hits) -> value (um); classes with < 200 hits fall back to the stated sigma"""
    tr = train_mask(F)
    m = clean(F, tr)
    k = key(F)
    dx = F["dx"] * 1e4
    tab = {}
    for c in np.unique(k[F["row"] >= 0]):
        sel = m & (k == c)
        tab[int(c)] = float(stat(dx[sel])) if sel.sum() >= 200 else None
    return tab


def rms100(d):
    """root mean square of the residuals within 100 um (tails of other hits do not set the width)"""
    d = d[np.abs(d) < 100]
    return np.sqrt(np.mean(d ** 2))


def keys(F, opts):
    """composite integer class key: FPGA-available class (module kind, geometry, parity) plus optional layer / sensor side / |tan x| bin"""
    k = HF.class_id(F, "lowonly" in opts, F.get("bendexact") if "fpga" in opts else None).astype(np.int64)
    if "layer" in opts:
        k = k * 16 + np.where(F["sub"] == 5, F["layer"], 8 + F["layer"])  # barrel layers 1-6, disks 1-5 (+8)
    if "side" in opts:
        k = k * 2 + np.arange(2)[None, :, None, None]
    if "ang" in opts:  # |tan x| from the circle fit on the cluster centres: 3 bins
        a = np.abs(np.nan_to_num(F["tan_x"]))
        k = k * 3 + (a > 0.03).astype(int) + (a > 0.10).astype(int)
    return np.where(F["row"] >= 0, k, -1)


def by_class(H, F, key, stat, bias=False, amb=1.0, Ftab=None, ktab=None):
    """key: integer class array.  New sigma along the pitch axis = stat(clean training residuals) per class (stated where < 200 clean hits);
    bias: also shift the clusters by the class's mean residual; amb: sigma factor for every cluster of a slot where the simhit made > 1 cluster
    (the file's hit list shows several clusters in one sensor slot: known at fit time)"""
    Ft, kt = (F, key) if Ftab is None else (Ftab, ktab)  # class tables from the muon training tracks (Ftab) also when applied to ttbar
    tr = train_mask(Ft)
    m = clean(Ft, tr)
    dx = Ft["dx"] * 1e4
    s_st, ex = HF.stated_sx(np.nan_to_num(H["cov"]).astype(np.float64), np.where(F["row"] >= 0, F["row"], 0))
    s_new, b_new = s_st.copy(), np.zeros_like(s_st)
    for c in np.unique(kt[Ft["row"] >= 0]):
        sel = m & (kt == c)
        if sel.sum() >= 200:
            s_new = np.where(key == c, stat(dx[sel]) * UM, s_new)
            b_new = np.where(key == c, dx[sel].mean() * UM, b_new)
    if amb != 1.0:
        s_new = np.where(np.broadcast_to(F["ncand"][..., None], s_new.shape) > 1, s_new * amb, s_new)
    out = dict(H)
    out["cov"] = HF.reshape_cov(H["cov"].astype(np.float64), F["row"], s_new).astype(np.float32)
    if bias:
        out["cand"] = (H["cand"] - (b_new[..., None] * ex).astype(np.float32)).astype(np.float32)
    return out


def em2(d, it=200):
    """zero-mean two-Gaussian mixture by EM on residuals d (um) -> f (core fraction), s1 < s2 (um)"""
    d = d[np.abs(d) < 150]
    s1, s2, f = 0.5 * d.std(), 2 * d.std(), 0.7
    for _ in range(it):
        g1 = f * np.exp(-0.5 * (d / s1) ** 2) / s1
        g2 = (1 - f) * np.exp(-0.5 * (d / s2) ** 2) / s2
        p = g1 / np.maximum(g1 + g2, 1e-300)
        f = p.mean()
        s1 = np.sqrt((p * d ** 2).sum() / max(p.sum(), 1e-9))
        s2 = np.sqrt(((1 - p) * d ** 2).sum() / max((1 - p).sum(), 1e-9))
    if s1 > s2:
        s1, s2, f = s2, s1, 1 - f
    return f, s1, s2


def mix_table(F, key, ncls=64):
    tr = train_mask(F)
    m = clean(F, tr)
    k = key(F)
    dx = F["dx"] * 1e4
    f, s1, s2 = np.full(ncls, 1.0), np.full(ncls, 26.0), np.full(ncls, 26.0)
    for c in np.unique(k[F["row"] >= 0]):
        sel = m & (k == c)
        if sel.sum() >= 200:
            f[c], s1[c], s2[c] = em2(dx[sel])
    return f, s1 * UM, s2 * UM


def nll_tables(F, key, smooth_um, floor=0.01, L=150.0, step=1.0, ncls=64):
    """signed sqrt(2 (NLL - NLL_min)) of each class's residual density (histogram of clean training residuals, Gaussian-smoothed, + a flat outlier floor)"""
    tr = train_mask(F)
    m = clean(F, tr)
    k = key(F)
    dx = F["dx"] * 1e4
    grid = np.arange(-L, L + step / 2, step)
    g = np.zeros((ncls, len(grid)))
    for c in np.unique(k[F["row"] >= 0]):
        d = dx[m & (k == c)]
        if len(d) < 200:
            g[c] = grid / 26.0  # stated Gaussian
            continue
        h = np.histogram(d, bins=np.append(grid - step / 2, grid[-1] + step / 2), density=True)[0]
        ker = np.exp(-0.5 * (np.arange(-4 * smooth_um, 4 * smooth_um + 1) / smooth_um) ** 2)
        p = np.convolve(h, ker / ker.sum(), mode="same")
        p = (1 - floor) * p + floor / (2 * L)
        nll = -np.log(p)
        g[c] = np.sign(grid) * np.sqrt(2 * np.maximum(nll - nll.min(), 0))
    return g, step, L


def apply(name, H, F, Ftab=None):
    """name = model[+option...]: -> (hits with new errors + class ids in H['cls'], mixture / likelihood tables or None)
    models: stated | simhits | cls (class sigma = rms of the residuals within 100 um) | cls_mix | cls_nll_s<um>
    options (cls): layer side ang bias amb<x> cut<x> (cut: scale of the robust-fit chi2 drop, applied by hmfit)"""
    base, *opts = name.split("+")
    H = dict(H)
    H["cls"] = HF.class_id(F)
    if base == "stated":
        return H, None
    if base == "simhits":  # diagnosis only: the simhit's local (x, y) on the module plane, stated errors, first candidate only
        Hm = dict(H)
        c = np.full_like(H["cand"], np.nan)
        ok = F["row"] >= 0
        r = np.where(ok, F["row"], 0)
        loc = np.stack([F["lx"] - F["dx"], F["ly"] - F["dy"], np.zeros_like(F["lx"])], -1)
        pos = np.stack([HF.G["px"][r], HF.G["py"][r], HF.G["pz"][r]], -1)
        g = pos + np.einsum("...ji,...j->...i", HF.ROT[r], loc)
        c[:, :, :, 0, :] = np.where(np.isnan(g[:, :, :, 0, :]), np.nan, g[:, :, :, 0, :])
        Hm["cand"] = c.astype(np.float32)
        return Hm, None
    amb = next((float(o[3:]) for o in opts if o.startswith("amb")), 1.0)
    Hm = by_class(H, F, keys(F, opts), rms100, bias="bias" in opts, amb=amb, Ftab=Ftab, ktab=None if Ftab is None else keys(Ftab, opts))
    if base == "cls":
        return Hm, None
    if base == "cls_mix":
        return Hm, mix_table(F, HF.class_id)
    if base.startswith("cls_nll"):
        return Hm, dict(nll=nll_tables(F, HF.class_id, float(base.split("_s")[1])))
    raise KeyError(name)
