"""reco-nn step 4: score the nets on the 12,126 muon test tracks (z0 on the prompt copies, d0 phi pT eta on the displaced copies),
choose the learning rate by the mean hold-out NLL of the 3 seeds, report the 3-seed mean of the per-seed 1 sigma (and the 3-seed ensemble),
fixed-point emulation of the chosen nets (fpga-config/train.py forward_fx, integer bits calibrated on the hold-out tracks as quantize.py),
baselines (fit, fit + LUT, stated fit + LUT, Cramer-Rao).  Writes results.json, test_errors.npz (per-track errors for the verifier), tables.md.
1 sigma = (P84.13 - P15.87)/2; d0 and z0 in um, phi in mrad, pT = pT_est/pT_true - 1 in %, eta in 1e-4."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HM = HERE.parent / "reco-hitmodel"
import evaluate as EV  # reco-improve (on PYTHONPATH); imports fpga-config/train.py as EV.T
T = EV.T
T5 = EV.TARGETS
SAMPLE = EV.SAMPLE
SETS = ("fit", "fit+sum", "fit+res", "fit+feat", "all")
SIZES = ("8x8", "16x16", "32x32", "256x128")
FXSIZES = ("8x8", "16x16", "32x32")
s68 = EV.s68


def corrected(e, mu, t):
    return 100 * ((1 + e / 100) / (1 + mu / 100) - 1) if t == "pt" else e - mu


def fx_pred(r, k, nh, x, ints):
    W = [(r[f"W{k}_{i}"], r[f"b{k}_{i}"]) for i in range(nh + 2)]
    mu, lv = T.forward_fx(W, x, ints)
    return mu[:, 0]


def main():
    cols = json.load(open(HERE / "ds" / "cols.json"))
    csets = {"fit": cols["glob"], "fit+res": cols["glob"] + cols["res"], "fit+feat": cols["glob"] + cols["feat"], "all": cols["glob"] + cols["res"] + cols["feat"], "fit+sum": cols["glob"] + cols["sum"]}
    D = {s: dict(np.load(HERE / "ds" / f"{s}.npz")) for s in ("hold_disp", "test_disp", "test_prompt")}
    # alignment with best_vs_sim (same 12,126 tracks, same order); failed fits count
    B = np.load(HERE.parent / "best_vs_sim_reco.npz")
    for s in ("test_disp", "test_prompt"):
        for c in ("pt", "eta", "c_t", "d0", "z0"):
            assert np.array_equal(B[f"{s}|truth|{c}"], D[s][c]), (s, c)
        assert len(D[s]["pt"]) == 12126
    failed = {s: int((~D[s]["ok"]).sum()) for s in ("test_disp", "test_prompt")}
    assert not any(failed.values()), failed
    ES = np.load(HM / "fits_hm" / "errors_stated.npz")
    EC = np.load(HM / "fits_hm" / "errors_cls+fpga.npz")
    align = max(float(np.abs(ES[f"test_disp|R2 chosen + LUT|{t}"] - B[f"test_disp|R2 chosen + LUT|{t}"]).max()) for t in ("d0", "phi", "pt", "eta"))
    print("alignment ok; max |stated fit+LUT here - best_vs_sim_reco| =", align, "failed fits", failed)
    regs = {s: EV.regions(D[s]["eta"], D[s]["pt"]) for s in ("test_disp", "test_prompt")}
    score = lambda e, t: EV.scores(e, regs[SAMPLE[t]])
    base, per = {}, {}
    for i, t in enumerate(T5):
        s = SAMPLE[t]
        base[t] = {"fit (class errors, no LUT)": score(D[s]["e"][:, i], t),
                   "fit + LUT (class errors, FPGA view)": score(EC[f"{s}|R2 chosen + LUT|{t}"], t),
                   "fit + LUT (stated errors)": score(ES[f"{s}|R2 chosen + LUT|{t}"], t)}
        if s == "test_prompt":
            base[t]["fit + beam line where it fits + LUT (class errors)"] = score(EC[f"{s}|R2 chosen, beam if it fits + LUT|{t}"], t)
        per[f"{s}|truth|{t}"] = None
    # limits
    L = json.load(open(HERE.parent / "reco-limits" / "limits.json"))["mu"]
    CR = json.load(open(HM / "crlb_summary.json"))
    for t in T5:
        base[t]["Cramer-Rao, calibrated stated errors + scattering (old)"] = L[t]["limit cal"]
        base[t]["Cramer-Rao, class errors + scattering (new)"] = CR["cls+fpga"]["ms"][t]
        base[t]["sim-hit nets (old deck)"] = L[t]["net_sim"]
    # nets
    res, errs, fxres = {}, {}, {}
    for size in SIZES:
        f = HERE / "runs" / f"{size}.npz"
        if not f.exists():
            continue
        r = dict(np.load(f))
        nets = json.loads(str(r["nets"]))
        H = [int(h) for h in r["hidden"]]
        nh = len(H)
        res[size], fxres[size] = {}, {}
        for s in SETS:
            res[size][s], fxres[size][s] = {}, {}
            n_in = len(csets[s])
            for i, t in enumerate(T5):
                ks = [k for k, n in enumerate(nets) if n[1] == t and n[2] == s]
                if not ks:
                    continue
                lrs = sorted({nets[k][0] for k in ks})
                nll = {lr: float(np.mean([r["best"][k] for k in ks if nets[k][0] == lr])) for lr in lrs}
                lr = min(nll, key=nll.get)
                sel = [k for k in ks if nets[k][0] == lr]
                sp = SAMPLE[t]
                e = D[sp]["e"][:, i]
                E = np.stack([corrected(e, r[f"mu_{sp}"][k], t) for k in sel])
                per_seed = [score(x, t) for x in E]
                ens = corrected(e, np.mean([r[f"mu_{sp}"][k] for k in sel], 0), t)
                mean = {g: float(np.mean([p[g] for p in per_seed])) for g in per_seed[0]}
                res[size][s][t] = dict(lr=lr, mean3=mean, seeds=per_seed, ensemble=score(ens, t), hold_nll=nll[lr],
                                       macs=T.macs(n_in, H), dsp=T.dsp(n_in, H), n_in=n_in)
                errs[f"{size}|{s}|{t}"] = ens.astype(np.float32)
                if size in FXSIZES and s in ("fit+res", "all", "fit", "fit+sum"):  # fixed point, bits from the hold-out
                    xm, xs = r["x_med"], r["x_sc"]
                    nz = lambda d: np.clip((d["X"][:, csets[s]] - xm[csets[s]]) / xs[csets[s]], -10, 10)
                    xh, xt = nz(D["hold_disp"]), nz(D[sp])
                    fxe, ints_all = [], []
                    for k in sel:
                        W = [(r[f"W{k}_{j}"], r[f"b{k}_{j}"]) for j in range(nh + 2)]
                        wb = T.ibits(max(np.abs(a).max() for w in W for a in w))
                        best = None
                        for inp in range(4, 8):
                            for act in range(4, 13):
                                ints = dict(inp=inp, wgt=wb, act=act)
                                mu = fx_pred(r, k, nh, xh, ints)
                                c = s68(corrected(D["hold_disp"]["e"][:, i], mu * r["y_sc"][i] + r["y_med"][i], t))
                                if best is None or c < best[0]:
                                    best = (c, ints)
                        ints_all.append(best[1])
                        mu = fx_pred(r, k, nh, xt, best[1]) * r["y_sc"][i] + r["y_med"][i]
                        fxe.append(corrected(e, mu, t))
                    fl = [score(x, t) for x in fxe]
                    fxres[size][s][t] = dict(mean3={g: float(np.mean([p[g] for p in fl])) for g in fl[0]}, ints=ints_all)
                    errs[f"{size}|{s}|{t}|fixed"] = np.mean(fxe, 0).astype(np.float32) if False else corrected(e, np.mean([fx_pred(r, k, nh, xt, ints_all[j]) * r["y_sc"][i] + r["y_med"][i] for j, k in enumerate(sel)], 0), t).astype(np.float32)
        print(size, "scored", flush=True)
    out = dict(baselines=base, nets=res, fixed=fxres, failed_fits=failed, alignment_stated_vs_best_vs_sim=align,
               counts={g: int(m.sum()) for g, m in regs["test_disp"].items()})
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
    np.savez_compressed(HERE / "test_errors.npz", **errs,
                        **{f"fit_nolut|{t}": D[SAMPLE[t]]["e"][:, i].astype(np.float32) for i, t in enumerate(T5)},
                        **{f"fit_lut|{t}": EC[f"{SAMPLE[t]}|R2 chosen + LUT|{t}"].astype(np.float32) for t in T5},
                        **{f"stated_lut|{t}": ES[f"{SAMPLE[t]}|R2 chosen + LUT|{t}"].astype(np.float32) for t in T5},
                        **{f"truth_{s}|{c}": D[s][c] for s in ("test_disp", "test_prompt") for c in ("pt", "eta", "c_t", "d0", "z0", "phi_t")})
    print("wrote results.json and test_errors.npz")


if __name__ == "__main__":
    main()
