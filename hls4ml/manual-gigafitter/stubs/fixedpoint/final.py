"""final evaluation of named fixed-point configurations: 1 sigma per cell (float vs fixed, with the LUT as in the float evaluation) and paired-bootstrap better/tie/worse
(evaluate_stubs wtl_task, B resamples, 95 %) against 'gigafit + Lorentz + LUT'; saturation counters.
  bash run.sh fixedpoint/final.py MODE CONFIGS.json [B=400] [OUT.json]
CONFIGS.json: {name: {"widths": {class: W, in_r, in_phi, in_z, lor}, "lut": {...} | null, "out": null | "cms" | W, "in": "w" | [wr, wphi, wz], "retrain_lut": false}}"""
import json
import os
import sys
import time

import numpy as np

import evaluate_stubs as ES
import fx
import lib

mode, cfgfile = sys.argv[1], sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 400
outf = sys.argv[4] if len(sys.argv) > 4 else f"final_{mode}.json"
CONF = json.load(open(cfgfile))
t0 = time.time()
ctx = ES.prepare("g17", mode)
pars, idx, D = ctx["pars"], ctx["idx"], ctx["D"]
REF = ES.G_ROWS[2]
print("prepare", f"{time.time() - t0:.0f} s", ctx["notes"], flush=True)
C = lib.Ctx(mode)
prof_cache = {}
res = dict(mode=mode, B=B, notes=ctx["notes"], n_common_float=int(ctx["common"].sum()), configs={})
res["sigma_float"] = {f"{p}|{g}|{ES.BINS[b]}": ES.s68(ctx["E"][REF][p][ctx["common"] & ES.HR.cell_mask(D, g, b)]) for p in pars for g in ES.REG for b in range(len(ES.BINS))}
res["n_cell"] = {f"{g}|{ES.BINS[b]}": int((ctx["common"] & ES.HR.cell_mask(D, g, b)).sum()) for g in ES.REG for b in range(len(ES.BINS))}
for name, c in CONF.items():
    t1 = time.time()
    w = c["widths"]
    cfg = lib.widths_cfg(w, c.get("lut"), c.get("in", "w"), c.get("out"), c.get("fmt", "fixed"))
    if isinstance(cfg["in"], list):
        cfg["in"] = tuple(cfg["in"])
    key = json.dumps([c.get("lut"), w.get("_prof")], sort_keys=True)
    if key not in prof_cache:
        pw = {k: None for k in w}
        prof_cache[key] = C.profile(lib.widths_cfg(pw, c.get("lut"), None))
    par, acc = fx.run(cfg, C.T, C.beam, prof_cache[key])
    Ptr = C.Ptr
    if c.get("retrain_lut"):  # LUT median errors from the fixed-point fit of the training tracks
        trn = "tr_0" if C.beam else "w_1"
        tr = np.load(ES.DATA / f"{trn}.npz")
        rt = ES.load_rows(trn, "lor")
        train = ((tr["evt"] // 7) % 10 != 0) & np.isfinite(rt["par"]).all(1)
        Ttr = fx.prepare({k: tr[k] for k in ("hr", "hl", "U", "lam", "mk")})
        Ptr_fx, _ = fx.run(cfg, Ttr, C.beam, prof_cache[key])
        Ptr = Ptr_fx[train]
    Pfx = np.stack([ES.take(par[:, j], idx) for j in range(5)], 1)
    row = ES.my_lut(C.Dtr, Ptr, D, Pfx, pars)
    com = ctx["common"].copy()
    for p in pars:
        com &= np.isfinite(row[p])
    ctx2 = dict(ctx)
    ctx2["E"], ctx2["common"] = {**ctx["E"], "fx": row}, com
    sig = {f"{p}|{g}|{ES.BINS[b]}": ES.s68(row[p][com & ES.HR.cell_mask(D, g, b)]) for p in pars for g in ES.REG for b in range(len(ES.BINS))}
    sigf2 = {f"{p}|{g}|{ES.BINS[b]}": ES.s68(ctx["E"][REF][p][com & ES.HR.cell_mask(D, g, b)]) for p in pars for g in ES.REG for b in range(len(ES.BINS))}
    r = ES.wtl(ctx2, ["fx"], B, refs=(REF,))[f"fx vs {REF}"]
    cnt = r["count"]
    ncell = sum(cnt.values())
    n_per_class = {k: acc["nel"][k] for k in acc["nel"]}
    flag = np.concatenate(acc["flags"])  # tracks with a saturated value
    fl_err = {}
    if flag.any():  # are they tracks the float fit gets wrong too? |float error| / 1 sigma of its cell is not available per track: use the float error of the track in report units
        for p in pars:
            e = np.abs(ctx["E"][REF][p])
            fl_err[p] = dict(median_abs_err_flagged=float(np.nanmedian(np.where(ES.take(flag.astype(float), idx) > 0, e, np.nan))), median_abs_err_all=float(np.nanmedian(e)), p99_abs_err_all=float(np.nanpercentile(e, 99)))
    res["configs"][name] = dict(widths=w, lut=c.get("lut") or lib.LUT0, out=c.get("out"), inp=cfg["in"], n_common=int(com.sum()), failed_vs_float_common=int(ctx["common"].sum() - com.sum()),
                                wtl=cnt, ncells=ncell, cells=r["cells"], sigma=sig, sigma_float_same_muons=sigf2,
                                sat=dict(float_error_of_flagged_tracks=fl_err, tracks_any=acc["trk"], tracks=acc["n"], tracks_per_class=acc["cls"], elements_per_class={k: acc["nsat"][k] for k in acc["nsat"]}, n_elements=n_per_class),
                                time_s=time.time() - t1)
    worst = max(((sig[k] / sigf2[k] - 1, k) for k in sig if np.isfinite(sig[k]) and np.isfinite(sigf2[k]) and res["n_cell"][k.split("|", 1)[1]] >= 100), default=(np.nan, ""))
    print(f"{name:34s} W/T/L {cnt['W']}/{cnt['T']}/{cnt['L']} of {ncell}  failed {res['configs'][name]['failed_vs_float_common']}  sat tracks {acc['trk']}/{acc['n']}  worst cell {worst[1]} {100 * worst[0]:+.2f} %  {time.time() - t1:.0f} s", flush=True)
    json.dump(res, open(lib.HERE / outf, "w"), default=float)
