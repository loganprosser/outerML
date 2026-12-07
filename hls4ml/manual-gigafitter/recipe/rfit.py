"""Study E: the classical gigafitter with study D's field correction inside study B's both-sensor fit. No nets, nothing fitted on test tracks.
Fit (field=True): FastFit seed (lower hits), chord arc lengths, then every Gauss-Newton step fits the hits minus the first-order field displacement of the helix it starts from
(bias/field.py delta_closed, 3 coefficients of bias/field_table.json); removal: chi2 of every hit on the field-corrected hits at the helix after the last step, drop the largest if > 11 (>= 5 hits),
then one more step with the displacement recomputed on the kept hits.  Variants (G.SPEC hit set / steps):  U2F = both sensors, 2 steps + removal + 1 step (the 3rd step ALWAYS, as study B's U2);
U0F = lower, 2 steps (study D 'fix'); U2LF = lower, 2 steps + removal + 1 step always (B's U2L recipe with the field); U2LFd = lower, the 3rd step only on tracks with a removed hit (study D 'fixrm' exactly).
  --check : beta = 0 against gfu.plain per track; U0F / U2LFd against study D's stored per-track errors (bias/data/fix_*_reco.npz); U2 / U0 against upgrade/fits.npz
  default : per-track errors of all variants on test_prompt, test_disp (recipe_fits.npz) and U2F on train_disp -> LUT (lut_f.json) -> U3F, U3F without the pT part (recipe_fits.npz)
Run: bash run.sh rfit.py [--check] [--procs 28]"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import field as FL
import fits_upgrade as FU
import gfu as G

HERE = Path(__file__).resolve().parent
UP = G.HERE
f64 = torch.float64
_D = {}


def delta(p, s, mk, tab):
    d = FL.delta_closed(p, s * mk, tab)
    return torch.cat([d, torch.zeros_like(d[..., :1])], -1) * mk[..., None]


def fit_field(b, spec, tab, always=True):
    """-> p, C, chi, s, kept mask (same outputs as gfu.plain)"""
    sel, steps, rem = G.SPEC[spec]
    mk, h = G.fit_mask(b, sel), b["h"]
    p, _ = G.seed(*G.lower_view(h, b["mk"], b["sens"]))
    s = G.chords(p, h, mk)
    W = G.wmat(b["U"], b["lam"])
    for _ in range(steps):
        p, s = G.gn(p, s, h - delta(p, s, mk, tab), W, mk, None)
    if rem:
        cm, i = G.chi_hits(p, s, h - delta(p, s, mk, tab), W, mk).max(1)
        drop = (cm > G.CUT) & (mk.sum(1) >= 5)
        mk2 = mk * (1 - drop[:, None].to(f64) * torch.nn.functional.one_hot(i, mk.shape[1]).to(f64))
        p2, s2 = G.gn(p, s, h - delta(p, s, mk2, tab), W, mk2, None)
        if always:
            p, s = p2, s2
        else:
            p, s = torch.where(drop[:, None], p2, p), torch.where(drop[:, None], s2, s)
        mk = mk2
    Np, _, _, _, _, chi = G.normal(p, s, h - delta(p, s, mk, tab), W, mk, None)
    return p, G.solve(Np, torch.zeros_like(p))[1], chi, s, mk


def run(task):
    i, j, name = task
    torch.set_num_threads(1)
    b = FU.batch(_D["D"], _D["O"], i, j)
    spec, field, always = VAR[name]
    with torch.no_grad():
        if field is None:
            p, C, chi, s, mk = G.plain(b, spec)
        else:
            p, C, chi, s, mk = fit_field(b, spec, TABS[field], always)
        return (G.errors(p, b).numpy(), (-p[:, 0] / G.K_FF).numpy(), torch.asinh(p[:, 4]).numpy(), ((G.fit_mask(b, G.SPEC[spec][0]) - mk).amax(1) > 0).numpy(),
                G.sigmas(p, C).numpy(), p.numpy())


# name -> (G.SPEC key, table key or None = plain gfu fit, 3rd step always)
VAR = dict(U0=("U0", None, True), U2=("U2", None, True), U2L=("U2L", None, True), U0F=("U0", "field", True), U2LF=("U2L", "field", True), U2LFd=("U2L", "field", False), U2F=("U2", "field", True),
           U2F_b0=("U2", "zero", True), U0F_b0=("U0", "zero", True))
TABS = {}


def fits(D, O, name, procs, size=4096):
    _D.update(D=D, O=O)
    n = len(D["mk"])
    with Pool(procs) as pool:
        out = pool.map(run, [(i, min(i + size, n), name) for i in range(0, n, size)], chunksize=1)
    return [np.concatenate([o[k] for o in out]) for k in range(6)]


def s68(e):
    return G.s68(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=28)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    coef = FL.load_table()
    TABS.update(field=FL.tables(coef), zero=FL.tables(np.zeros(3)))
    OLD = G.OLD
    out, chk = {}, {}
    for name in ("test_prompt", "test_disp"):
        O = dict(np.load(OLD / f"{name}.npz"))
        D = dict(np.load(UP / "data" / f"{name}.npz"))
        G.NL[0] = int((D["mk"] * (1 - D["sens"])).sum(1).max())
        for v in (("U0", "U2", "U0F_b0", "U2F_b0", "U0F", "U2LFd") if a.check else ("U0", "U2", "U2L", "U0F", "U2LF", "U2LFd", "U2F")):
            e, c, eta, dr, sg, p = fits(D, O, v, a.procs)
            out |= {f"{name}|{v}|e": e, f"{name}|{v}|c": c, f"{name}|{v}|eta": eta, f"{name}|{v}|drop": dr, f"{name}|{v}|sig": sg, f"{name}|{v}|p": p}
            print(name, v, [round(s68(e[:, i]), 4) for i in range(5)], "removed", float(dr.mean()), flush=True)
        if a.check:
            fu = np.load(UP / "fits.npz")
            for v, ref in (("U0F_b0", "U0"), ("U2F_b0", "U2")):  # beta = 0 against the plain gfu fit, this run's code path and upgrade/fits.npz
                d = np.abs(out[f"{name}|{v}|p"] - out[f"{name}|{ref}|p"]).max()
                ds = np.abs(out[f"{name}|{v}|sig"] / out[f"{name}|{ref}|sig"] - 1).max()
                de = np.abs(out[f"{name}|{v}|e"] - out[f"{name}|{ref}|e"]).max(0)
                dfu = np.nanmax(np.abs(out[f"{name}|{ref}|e"] - fu[f"{name}|{ref}|e"]), 0)
                chk[f"{name}|{v}_vs_{ref}"] = dict(max_abs_diff_perigee=float(d), max_rel_diff_predicted_sigma=float(ds), max_abs_diff_error=de.tolist(), ref_vs_fits_npz_max_abs_diff=dfu.tolist(),
                                                  same_removed=bool((out[f"{name}|{v}|drop"] == out[f"{name}|{ref}|drop"]).all()))
            fd = np.load(UP.parent / "bias" / "data" / f"fix_{name}_reco.npz")
            for v, k in (("U0F", "e_fix"), ("U2LFd", "e_fixrm")):  # study D's stored per-track errors (its own 6-slot code path)
                diff = np.abs(out[f"{name}|{v}|e"] - fd[k])
                chk[f"{name}|{v}_vs_D_{k}"] = dict(max_abs_diff_error=np.nanmax(diff, 0).tolist(), n_tracks_diff_gt_1e3_sigma_frac=[int((diff[:, i] > 1e-3 * s68(fd[k][:, i])).sum()) for i in range(5)],
                                                   s68_mine=[s68(out[f"{name}|{v}|e"][:, i]) for i in range(5)], s68_D=[s68(fd[k][:, i]) for i in range(5)])
    if a.check:
        json.dump(chk, open(HERE / "check.json", "w"), indent=1)
        print(json.dumps(chk, indent=1))
        return
    # LUT of U3F: median error per (charge of c) x (|eta| bin) x (|c| octile) of the TRAINING tracks' U2F fits (z0: un-mirrored copies), frozen
    O = dict(np.load(OLD / "train_disp.npz"))
    D = dict(np.load(UP / "data" / "train_disp.npz"))
    G.NL[0] = int((D["mk"] * (1 - D["sens"])).sum(1).max())
    e, c, eta, dr, sg, p = fits(D, O, "U2F", a.procs)
    print("train U2F fits:", len(e), "non-finite", int((~np.isfinite(e)).any(1).sum()), "hit removed on", float(dr.mean()), flush=True)
    mirror = O["mirror"].astype(bool)
    L = {t: FU.fit_lut(e[:, i], c, eta, ~mirror if t == "z0" else np.ones(len(e), bool)) for i, t in enumerate(G.PAR)}
    json.dump(L, open(HERE / "lut_f.json", "w"))
    for name in ("test_prompt", "test_disp"):
        u3 = np.stack([FU.apply_lut(L[t], out[f"{name}|U2F|e"][:, i], out[f"{name}|U2F|c"], out[f"{name}|U2F|eta"], t) for i, t in enumerate(G.PAR)], 1)
        out[f"{name}|U3F|e"] = u3
        out[f"{name}|U3Fnopt|e"] = np.concatenate([u3[:, :3], out[f"{name}|U2F|e"][:, 3:4], u3[:, 4:]], 1)
        for v in ("U3F", "U3Fnopt"):
            print(name, v, [round(s68(out[f"{name}|{v}|e"][:, i]), 4) for i in range(5)], flush=True)
    out |= {"train|U2F|e": e[::50], "train|U2F|drop": dr[::50]}
    np.savez(HERE / "recipe_fits.npz", **out)
    json.dump(dict(train_tracks=len(e), train_removed_fraction=float(dr.mean()), train_nonfinite=int((~np.isfinite(e)).any(1).sum()),
                   lut_n={t: L[t]["n"] for t in L}), open(HERE / "train_info.json", "w"))


if __name__ == "__main__":
    main()
