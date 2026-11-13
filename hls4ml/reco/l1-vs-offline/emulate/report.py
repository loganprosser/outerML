"""Table of (i)-(iv): 1-sigma (reco-improve/evaluate.s68) of the best variant per parameter on the 12,126 displaced test tracks.
Best variants as best_vs_sim.json: d0, phi, pT = R2 chosen + LUT; z0, eta = FPGA chosen (no LUT). LUT trained on the same mode's training rows
(every 8th of reco-improve's 200k), as evaluate.add_luts. (i) is also given with the published 200k-row LUT. Writes report.json.
Run on lnx4555 like run_emulate.sh (python .../report.py)."""
import json
from pathlib import Path

import numpy as np

import evaluate as EV

HERE = Path(__file__).resolve().parent
RI = EV.HERE
T5, UNIT = EV.TARGETS, dict(d0="um", z0="mm", phi="mrad", pt="%", eta="1e-4")
SCALE = dict(d0=1, z0=1e-3, phi=1, pt=1, eta=1)
BEST = dict(d0="R2 chosen + LUT", z0="FPGA chosen", phi="R2 chosen + LUT", pt="R2 chosen + LUT", eta="FPGA chosen")
GROUPS = ("all", "barrel", "pT 135-inf")


def load(path):
    f = np.load(path)
    return dict(out=f["out"], V=list(f["variants"]), rows=f["rows"], info=f["info"] if "info" in f else None)


def errors(f, d):
    return EV.mu_errors(f, d)


def main():
    d = dict(np.load(EV.FC / "data_reco" / "test_disp.npz"))
    tr = dict(np.load(EV.FC / "data_reco" / "train_disp.npz"))
    n_tr = len(tr["d0"])
    reg = EV.regions(d["eta"], d["pt"])
    base_test = EV.load("test_disp")
    base_train = EV.load("train")
    sub = base_train["rows"][::8]
    res, extra = {}, {}

    def train_part(f_tr):
        rows = f_tr["rows"]
        t = {k: v[rows] for k, v in tr.items()}
        return EV.mu_errors(f_tr, t), (rows // (n_tr // EV.T.K_COPIES)) % 2 == 1

    def table(name, f, f_tr):
        E = errors(f, d)
        E_tr, mirrored = train_part(f_tr)
        v, vt = f["V"].index("R2 chosen"), f_tr["V"].index("R2 chosen")
        E["R2 chosen + LUT"] = {}
        for t in T5:
            m = EV.lut(E_tr["R2 chosen"][t], f_tr["out"][:, vt, :5], f["out"][:, v, :5])
            E["R2 chosen + LUT"][t] = EV.corrected(E["R2 chosen"][t], m, t)
        res[name] = {t: {g: EV.s68(E[BEST[t]][t][reg[g]]) * SCALE[t] for g in reg} for t in T5}
        extra[name] = {v: {t: EV.s68(e[t]) * SCALE[t] for t in T5} for v, e in E.items()}
        nf = int(np.isnan(f["out"][:, 0, 0]).sum())
        res[name]["tracks_not_fitted"] = nf
        res[name]["tracks_not_fitted_FPGA"] = int(np.isnan(f["out"][:, 1, 0]).sum())

    # (i): the reco-improve arrays, restricted to the two variants, with the published 200k LUT and with the 1-in-8 subset
    def pick(f, rows=None):
        i = [f["V"].index(v) for v in ("R2 chosen", "FPGA chosen")]
        g = dict(out=f["out"][:, i], V=["R2 chosen", "FPGA chosen"], rows=f["rows"])
        if rows is not None:
            m = np.isin(f["rows"], rows)
            g = dict(out=g["out"][m], V=g["V"], rows=g["rows"][m])
        return g
    table("(i) baseline, 200k-row LUT (published)", pick(base_test), pick(base_train))
    table("(i) baseline, 1-in-8 LUT", pick(base_test), pick(base_train, sub))
    for name, mode in (("(ii) lower + bend (half-strip)", "half"), ("(iii) bend 3/4-bit + window", "keep"), ("(iv) lower only", "low"),
                       ("(iii-strict) as (iii), unpaired module also dropped", "code"), ("(iii-T) as (iii), Tracklet decode table", "keepT")):
        p = HERE / f"fits_test_disp_{mode}.npz"
        if not p.exists():
            continue
        table(name, load(p), load(HERE / f"fits_train_disp_{'code' if mode == 'code' else mode}.npz"))
        info = np.load(p)["info"]
        if info.shape[1] < 8:  # half / low: written before the bookkeeping columns existed; no window there anyway
            continue
        res[name]["modules"] = dict(total=int(info[:, 0].sum()), unpaired=int(info[:, 1].sum()), paired=int(info[:, 3].sum()),
                                    dropped_by_window=int(info[:, 2].sum()), pairs=int(info[:, 6].sum()), pairs_out_of_window=int(info[:, 7].sum()))
    print(f"{'':44s}" + "".join(f"{t + ' [' + UNIT[t] + ']':>26s}" for t in T5))
    for name, r in res.items():
        for g in GROUPS:
            print(f"{name[:34]:34s} {g:>10s}" + "".join(f"{r[t][g]:26.4g}" for t in T5))
        print("   not fitted:", r["tracks_not_fitted"], r["tracks_not_fitted_FPGA"], r.get("modules", ""))
    (HERE / "report.json").write_text(json.dumps(dict(best=res, all_variants=extra), indent=1))


if __name__ == "__main__":
    main()
