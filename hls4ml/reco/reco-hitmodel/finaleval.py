"""Final evaluation of hit-model fits on the 12,126 muon test tracks: reco-improve/evaluate.py's definitions (1 sigma = (P84.13 - P15.87)/2; d0, z0 um; phi mrad;
pT %; eta 1e-4), + LUT (median error per charge x |eta| bin x |c| octile of the training fits, subtracted), beam line where it fits (chi2 rise < 9).
usage: finaleval.py <out.json> <model> [<model> ...]      needs fits_hm/<model>_{test_disp,test_prompt,train_disp}.npz
Writes the json (model -> split -> variant -> target -> group -> value) and fits_hm/errors_<model>.npz (per-track errors of the headline variants)."""
import json
import sys
import numpy as np
import hmfit as HF
import evaluate as EV

FC, T5 = EV.FC, EV.TARGETS
HERE = HF.HERE
BASES = ("R2 chosen", EV.BEAM)


def load(model, split):
    f = np.load(HERE / "fits_hm" / f"{model}_{split}.npz")
    V, out = list(f["variants"]), f["out"]
    b, r = V.index("R2 chosen + beam"), V.index("R2 chosen")
    use = out[:, b, 17] < EV.CUT_BEAM
    out = np.concatenate([out, np.where(use[:, None], out[:, b], out[:, r])[:, None]], 1)
    return dict(out=out, V=V + [EV.BEAM], rows=f["rows"], beam_used=use)


def evaluate(model):
    EV.LUT_BASES = BASES
    ftr = load(model, "train_disp")
    tr = dict(np.load(FC / "data_reco" / "train_disp.npz"))
    n_tr = len(tr["d0"])
    tr = {k: v[ftr["rows"]] for k, v in tr.items()}
    mirrored = (ftr["rows"] // (n_tr // EV.T.K_COPIES)) % 2 == 1
    E_tr = EV.mu_errors(ftr, tr)
    res, per_track = {}, {}
    for split in ("test_disp", "test_prompt"):
        f = load(model, split)
        d = dict(np.load(FC / "data_reco" / f"{split}.npz"))
        assert np.array_equal(f["rows"], np.arange(len(d["pt"])))
        E = EV.mu_errors(f, d)
        EV.add_luts(E, f, E_tr, ftr, mirrored)
        reg = EV.regions(d["eta"], d["pt"])
        res[split] = {v: {t: EV.scores(E[v][t], reg) for t in T5} for v in E if v in BASES + tuple(b + " + LUT" for b in BASES) + ("W2 chosen",)}
        res[split]["_failed"] = {v: int(np.isnan(f["out"][:, i, 0]).sum()) for i, v in enumerate(f["V"])}
        res[split]["_beam_used"] = float(f["beam_used"].mean())
        res[split]["_counts"] = {k: int(m.sum()) for k, m in reg.items()}
        for v in ("R2 chosen + LUT", EV.BEAM + " + LUT"):
            for t in T5:
                per_track[f"{split}|{v}|{t}"] = E[v][t].astype(np.float32)
    return res, per_track


if __name__ == "__main__":
    out = {}
    for m in sys.argv[2:]:
        out[m], pt = evaluate(m)
        np.savez_compressed(HERE / "fits_hm" / f"errors_{m}.npz", **pt)
        print(m, "done", flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
