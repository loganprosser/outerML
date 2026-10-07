"""Generate all booktabs table fragments for the part-4 summary PDF.

Every number in the PDF comes from this script so the tables are internally
consistent: one z-kink flag (z-only, 0.02), one catastrophe definition
(|d0 err| > 1cm OR |dz err| > 10cm), one veto (|ff d0| > 500um OR sig > 25um).
"""
import json
import numpy as np
from scipy import stats

OUT = "summary_newdata/tables"
D0, DZ = 3, 4
PT_BINS = [(1.9, 3), (3, 5), (5, 10), (10, 20), (20, np.inf)]
PT_LABELS = ["1.9--3", "3--5", "5--10", "10--20", "$>$20"]


def z_kink_flag(x):
    masks = x[:, 4::5][:, :6] > 0.5
    r, z = x[:, 3::5][:, :6], x[:, 2::5][:, :6]
    flag = np.zeros(len(x), bool)
    for i in range(len(x)):
        m2 = masks[i]
        rs, zs = r[i][m2], z[i][m2]
        if len(rs) < 4:
            continue
        o = np.argsort(rs)
        rs, zs = rs[o], zs[o]
        h = len(rs) // 2
        flag[i] = abs(np.polyfit(rs[-h:], zs[-h:], 1)[0] - np.polyfit(rs[:h], zs[:h], 1)[0]) > 0.02
    return flag


def nhits(x):
    return (x[:, 4::5][:, :6] > 0.5).sum(1)


def fmt(v, nd=1):
    return f"{v:.{nd}f}"


def med_p99(e, scale=1e4):
    return np.median(e) * scale, np.quantile(e, 0.99) * scale


# ---------------------------------------------------------------- load samples
samples = {}

d = np.load("xgb_study/data.npz")
vi = d["val_idx"]
x_mu = d["x"][vi]
t_mu = d["y_truth_raw"][vi]
f_mu = d["fast_fit_raw"][vi]
nn_mu = d["nn_pred"][vi]
sig_mu = np.abs(d["nn_sigma"][vi][:, D0]) * 1e4
samples["muon"] = dict(
    x=x_mu, t=t_mu, f=f_mu, pred=nn_mu, sig=sig_mu,
    kink=z_kink_flag(x_mu), nh=nhits(x_mu),
    pt=1.0 / np.abs(t_mu[:, 0]),
    prompt=np.abs(t_mu[:, D0]) * 1e4 < 100,
    eta=d["abs_eta"][vi],
)

for name in ("6pion", "ttbar"):
    nd = np.load(f"newdata/{name}_arrays.npz")
    x = nd["x"]
    t = nd["y_truth_raw"]
    f = nd["fast_fit_raw"]
    sig = np.abs(nd["nn_sigma"][:, D0]) * 1e4
    samples[name] = dict(
        x=x, t=t, f=f, pred=f + nd["nn_resid"], sig=sig,
        kink=z_kink_flag(x), nh=nhits(x),
        pt=1.0 / np.abs(t[:, 0]),
        prompt=np.abs(t[:, D0]) * 1e4 < 100,
    )

# eta: y_truth_raw col 1 is signed eta (verified: |t[:,1]| == abs_eta exactly
# on the muon sample where abs_eta is stored).
for s in samples.values():
    s["eta"] = np.abs(s["t"][:, 1])

for s in samples.values():
    s["clean"] = ~s["kink"]
    s["clean_prompt"] = s["clean"] & s["prompt"]
    e = np.abs(s["pred"] - s["t"])
    s["err"] = e
    s["cat"] = (e[:, D0] > 1.0) | (e[:, DZ] > 10.0)
    s["e_d0_um"] = e[:, D0] * 1e4
    s["ff_cat"] = (np.abs(s["f"] - s["t"])[:, D0] > 1.0) | (np.abs(s["f"] - s["t"])[:, DZ] > 10.0)
    s["veto"] = (np.abs(s["f"][:, D0]) * 1e4 > 500) | (s["sig"] > 25)
    s["escalate"] = s["kink"] | s["veto"]

# ------------------------------------------------------- 1. matched-pt transfer
lines = [
    r"\begin{tabular}{lrrrrr}", r"\toprule",
    r"$p_T$ bin [GeV] & " + " & ".join(PT_LABELS) + r" \\", r"\midrule",
]
for name, label in (("muon", "muon holdout"), ("6pion", "6-pion"), ("ttbar", r"ttbar PU200")):
    s = samples[name]
    row = []
    for lo, hi in PT_BINS:
        m = s["clean_prompt"] & (s["pt"] >= lo) & (s["pt"] < hi)
        med, p99 = med_p99(s["e_d0_um"][m], 1.0)
        row.append(f"{med:.1f} / {p99:.0f}")
    lines.append(f"{label} & " + " & ".join(row) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/transfer.tex", "w").write("\n".join(lines))

# ------------------------------------------------------------------ 2. bands
bands = [("barrel", 0.0, 1.1), ("transition", 1.1, 1.8), ("endcap", 1.8, 9.9)]
lines = [
    r"\begin{tabular}{lrrrr}", r"\toprule",
    r" & barrel & transition & endcap & all \\", r"\midrule",
]
for name, label in (("muon", "muon holdout"), ("6pion", "6-pion"), ("ttbar", r"ttbar PU200")):
    s = samples[name]
    row = []
    for bname, lo, hi in bands + [("all", 0.0, 9.9)]:
        m = s["clean_prompt"] & (s["eta"] >= lo) & (s["eta"] < hi)
        med, _ = med_p99(s["e_d0_um"][m], 1.0)
        row.append(f"{med:.1f}")
    lines.append(f"{label} & " + " & ".join(row) + r" \\")
lines.append(r"\midrule")
# signed bias rows, per band (same order as the rows above)
bias_labels = {"muon": r"\quad signed bias (muon)", "6pion": r"\quad signed bias (6-pion)", "ttbar": r"\quad signed bias (ttbar)"}
for name, label in (("muon", bias_labels["muon"]), ("6pion", bias_labels["6pion"]), ("ttbar", bias_labels["ttbar"])):
    s = samples[name]
    row = []
    for bname, lo, hi in bands + [("all", 0.0, 9.9)]:
        m = s["clean_prompt"] & (s["eta"] >= lo) & (s["eta"] < hi)
        signed = (s["pred"] - s["t"])[m, D0] * 1e4
        row.append(f"{np.median(signed):+.1f}")
    lines.append(f"{label} & " + " & ".join(row) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/bands.tex", "w").write("\n".join(lines))

# --------------------------------------------------- 3. catastrophe attribution
lines = [
    r"\begin{tabular}{llrrrr}", r"\toprule",
    r"sample & fit & $N_{\rm cat}$ & caught & recall (flaggable) & unexplained \\", r"\midrule",
]
for name, label in (("6pion", "6-pion"), ("ttbar", r"ttbar PU200")):
    s = samples[name]
    fl = s["nh"] >= 4
    for tag, cat in (("FastFit", s["ff_cat"]), ("NN", s["cat"])):
        ncat = int(cat.sum())
        caught = int((cat & s["kink"]).sum())
        flaggable = int((cat & fl).sum())
        unexp = int((cat & ~s["kink"] & fl).sum())
        rec = f"{100 * caught / max(flaggable, 1):.0f}\\%"
        lines.append(
            f"{label} & {tag} & {ncat} ({100 * cat.mean():.1f}\\%) & {caught} & "
            f"{caught}/{flaggable} = {rec} & {unexp} \\\\"
        )
    lines.append(r"\addlinespace")
s = samples["muon"]
lines.append(
    f"muon holdout & NN & {int(s['cat'].sum())} (0.0\\%) & 0 & --- & 0 \\\\"
)
lines += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/catastrophes.tex", "w").write("\n".join(lines))

# ------------------------------------------------------------ 4. displaced tracks
d_bins = [(100, 500), (500, 2000), (2000, np.inf)]
lines = [
    r"\begin{tabular}{llrrrrr}", r"\toprule",
    r"sample & $|d_0^{\rm truth}|$ [$\mu$m] & $n$ & FF err med & NN err med & $|{\rm pred}|/|{\rm truth}|$ & NN $>1$cm \\",
    r"\midrule",
]
for name, label in (("6pion", "6-pion"), ("ttbar", r"ttbar PU200")):
    s = samples[name]
    m0 = s["clean"] & (np.abs(s["t"][:, D0]) * 1e4 >= 100)
    tr = np.abs(s["t"][m0, D0]) * 1e4
    nn_abs = np.abs(s["pred"][m0, D0]) * 1e4
    ff_abs = np.abs(s["f"][m0, D0]) * 1e4
    e_nn = np.abs(s["e_d0_um"][m0])
    e_ff = np.abs(s["f"][m0, D0] - s["t"][m0, D0]) * 1e4
    for i, (lo, hi) in enumerate(d_bins):
        m = (tr >= lo) & (tr < hi)
        if m.sum() == 0:
            continue
        hi_s = r"$\infty$" if np.isinf(hi) else str(hi)
        ratio = np.median(nn_abs[m] / tr[m])
        pct = 100 * (e_nn[m] > 1e4).mean()
        lines.append(
            f"{label if i == 0 else ''} & {lo}--{hi_s} & {int(m.sum())} & "
            f"{np.median(e_ff[m]):.0f} & {np.median(e_nn[m]):.0f} & "
            f"{ratio:.3f} & {pct:.0f}\\% \\\\"
        )
    lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/displaced.tex", "w").write("\n".join(lines))

# --------------------------------------------------------- 5. combined training
cfgs = [
    ("muon_only", "muon only (current model)"),
    ("muon_ttbar", r"muon + ttbar"),
    ("muon_pion_ttbar", r"muon + pion + ttbar"),
    ("muon_new_clean", r"muon + new (kink-filtered)"),
]
lines = [
    r"\begin{tabular}{lrrrrrr}", r"\toprule",
    r"training set & \multicolumn{2}{c}{muon holdout [$\mu$m]} & \multicolumn{2}{c}{ttbar [$\mu$m]} & \multicolumn{2}{c}{pion [$\mu$m]} \\",
    r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
    r" & med & p99 & med & p99 & med & p99 \\",
    r"\midrule",
]
cc = json.load(open("runs_combined/config_comparison.json"))
for key, label in cfgs:
    row = [label]
    for pop in ("muon_holdout", "ttbar_val", "pion_all"):
        c = cc[key][pop]["clean_prompt"]
        row += [f"{c['med_um']:.2f}", f"{c['p99_um']:.0f}"]
    lines.append(" & ".join(row) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/configs.tex", "w").write("\n".join(lines))

# ------------------------------------------------------------------- 6. XGB transfer
# numbers from newdata/xgb_newdata_eval.py run on the same clean+prompt
# populations (z-only kink flag), d0 med / p99 in um
xgb = {
    "6pion": {"fastfit": (48.0, 148093.0), "nn": (10.3, 438.0), "xgb": (30.1, 147301.0), "hybA": (10.3, 469.1)},
    "ttbar": {"fastfit": (333.7, 179827.0), "nn": (12.1, 1153.5), "xgb": (144.4, 179064.0), "hybA": (12.1, 1128.8)},
}
lines = [
    r"\begin{tabular}{llrr}", r"\toprule",
    r"sample & model & med [$\mu$m] & p99 [$\mu$m] \\", r"\midrule",
]
order = [("fastfit", "FastFit"), ("nn", "NN"), ("xgb", "XGB 25$\\times$3"), ("hybA", "hybrid A")]
for name, label in (("6pion", "6-pion"), ("ttbar", r"ttbar PU200")):
    for i, (k, kl) in enumerate(order):
        med, p99 = xgb[name][k]
        lines.append(f"{label if i == 0 else ''} & {kl} & {med:.1f} & {p99:.0f} \\\\")
    lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/xgb.tex", "w").write("\n".join(lines))

# ------------------------------------------------------------------ 7. recipe
lines = [
    r"\begin{tabular}{lrrrrr}", r"\toprule",
    r"sample & escalate & kept $n$ & kept med [$\mu$m] & kept p99 [$\mu$m] & kept $N_{\rm cat}$ \\",
    r"\midrule",
]
for name, label in (("muon", "muon holdout"), ("6pion", "6-pion"), ("ttbar", r"ttbar PU200")):
    s = samples[name]
    keep = ~s["escalate"]
    med, p99 = med_p99(s["e_d0_um"][keep], 1.0)
    ncat = int((s["cat"] & keep).sum())
    lines.append(
        f"{label} & {100 * s['escalate'].mean():.1f}\\% & {int(keep.sum())} & "
        f"{med:.1f} & {p99:.0f} & {ncat} \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/recipe.tex", "w").write("\n".join(lines))

# ttbar escalation by pt (second half of recipe table block)
s = samples["ttbar"]
row = []
for lo, hi in PT_BINS:
    m = (s["pt"] >= lo) & (s["pt"] < hi)
    row.append(f"{100 * s['escalate'][m].mean():.0f}\\%")
lines = [
    r"\begin{tabular}{lrrrrr}", r"\toprule",
    r"$p_T$ bin [GeV] & " + " & ".join(PT_LABELS) + r" \\", r"\midrule",
    r"ttbar escalation & " + " & ".join(row) + r" \\",
    r"\bottomrule", r"\end{tabular}",
]
open(f"{OUT}/recipe_pt.tex", "w").write("\n".join(lines))

print("tables written to", OUT)
