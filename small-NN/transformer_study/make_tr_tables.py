"""Analyze transformer sweep results -> tables + plots for the part-5 PDF.

Run with codex venv (no torch needed):
  /Users/logan/Documents/dev/classe/trackDL/outerML/d0-recovery/codex/.venv/bin/python make_tr_tables.py
Reads runs_tr/*/metrics.json + xgb_tr_results.json; writes summary_tr/tables/*.tex
and summary_tr/plots/*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs_tr"
OUT = HERE / "summary_tr"
D0, DZ, PHI = 3, 4, 2

# part-2 MLP references (runs_full, shared rng(42) 80/20 split, same val tracks)
MLP_REF = {
    "MLP 256x128 hetero (43k)": {"d0_rmse_um": 12.07, "d0_med_um": 6.81, "d0_r": 0.138,
                                  "params": 43402, "macs": None},
}


def load_runs():
    rows = []
    for mp in sorted(RUNS.glob("*/metrics.json")):
        m = json.loads(mp.read_text())
        if "config" not in m:      # e.g. two-stage assembly (no TRConfig)
            continue
        m["_dir"] = mp.parent.name
        rows.append(m)
    return rows


def fmt(v, nd=1):
    return f"{v:.{nd}f}"


def main():
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if not runs:
        print("no runs yet")
        return

    # ------------------------------------------------ main scaling table
    # hetero scaling runs: d{dm}L{nl}_hetero_s{seed}  (canonical recipe only)
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"model & params & med [$\mu$m] & p99 [$\mu$m] & RMSE [$\mu$m] & $r$ & seed(s) \\",
             r"\midrule"]
    # group by config
    from collections import defaultdict
    groups = defaultdict(list)
    for m in runs:
        if "recipe" in m:            # recipe variants -> their own table
            continue
        c = m["config"]
        key = (c["d_model"], c["n_layers"], c["hetero"], c.get("pooling", "cls"),
               c.get("use_pos", True), c.get("use_mask", True))
        groups[key].append(m)
    # MLP reference row first
    ref = MLP_REF["MLP 256x128 hetero (43k)"]
    lines.append(
        f"MLP 256$\\times$128 hetero (part 2) & {ref['params']:,} & "
        f"{ref['d0_med_um']:.1f} & --- & {ref['d0_rmse_um']:.2f} & {ref['d0_r']:.3f} & 42 \\\\")
    order = sorted([k for k in groups if k[2] and k[3] == "cls" and k[4] and k[5]],
                   key=lambda k: k[0] * k[1])
    for key in order:
        dm, nl, het, pool, pos, mask = key
        ms = groups[key]
        seeds = ", ".join(str(m["config"]["seed"]) for m in ms)
        label = f"TR d{dm}$\\times$L{nl} hetero"
        for m in ms:
            lines.append(
                f"{label} & {m['n_params']:,} & {m['d0_med_um']:.2f} & "
                f"{m['d0_p99_um']:.1f} & {m['d0_rmse_um']:.2f} & {m['d0_r']:.3f} & "
                f"{m['config']['seed']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tables" / "scaling.tex").write_text("\n".join(lines))

    # ------------------------------------------------ recipe table
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"recipe (64$\times$4) & loss & med [$\mu$m] & p99 [$\mu$m] & RMSE [$\mu$m] \\",
             r"\midrule"]
    ref_het = min((m for m in runs if "recipe" not in m
                   and m["config"]["hetero"] and m["config"]["d_model"] == 64
                   and m["config"]["n_layers"] == 4
                   and m["config"].get("pooling", "cls") == "cls"
                   and m["config"].get("use_pos", True) and m["config"].get("use_mask", True)),
                  key=lambda m: m["d0_rmse_um"])
    lines.append(f"canonical (no warmup) & hetero & {ref_het['d0_med_um']:.2f} & "
                 f"{ref_het['d0_p99_um']:.1f} & {ref_het['d0_rmse_um']:.2f} \\\\")
    ref_mean = min((m for m in runs if "recipe" not in m
                    and not m["config"]["hetero"] and m["config"]["d_model"] == 64
                    and m["config"]["n_layers"] == 4), key=lambda m: m["d0_rmse_um"])
    lines.append(f"canonical (no warmup) & mean-only & {ref_mean['d0_med_um']:.2f} & "
                 f"{ref_mean['d0_p99_um']:.1f} & {ref_mean['d0_rmse_um']:.2f} \\\\")
    rec_label = {"warm3e4": "lr 3e-4 + 50-ep warmup",
                 "warm1e3": "lr 1e-3 + 50-ep warmup",
                 "warm3e4wd": "lr 3e-4 + warmup + wd 1e-2"}
    for m in sorted((m for m in runs if "recipe" in m), key=lambda m: m["name"]):
        loss = "hetero" if m["config"]["hetero"] else "mean-only"
        tag = m["name"].rsplit("_", 1)[-1]
        lines.append(f"{rec_label.get(tag, tag)} & {loss} & {m['d0_med_um']:.2f} & "
                     f"{m['d0_p99_um']:.1f} & {m['d0_rmse_um']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tables" / "recipe.tex").write_text("\n".join(lines))

    # ------------------------------------------------ loss comparison table
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"model & med [$\mu$m] & p99 [$\mu$m] & RMSE [$\mu$m] & $\sigma$ spearman & gate25 kept RMSE \\",
             r"\midrule"]
    for label, filt in (
        ("TR 64$\\times$4 hetero", lambda c: c["hetero"] and c["d_model"] == 64 and c["n_layers"] == 4 and c.get("pooling", "cls") == "cls" and c.get("use_pos", True) and c.get("use_mask", True)),
        ("TR 64$\\times$4 mean-only", lambda c: (not c["hetero"]) and c["d_model"] == 64 and c["n_layers"] == 4 and c.get("pooling", "cls") == "cls" and c.get("use_pos", True) and c.get("use_mask", True)),
    ):
        for m in runs:
            if "recipe" in m:
                continue
            if filt(m["config"]):
                sp = m.get("sigma_d0_spearman")
                sp_s = f"{sp:.2f}" if sp is not None else "---"
                g = m.get("gate25_kept_rmse_um")
                g_s = f"{g:.2f}" if g is not None else "---"
                lines.append(f"{label} s{m['config']['seed']} & {m['d0_med_um']:.2f} & "
                             f"{m['d0_p99_um']:.1f} & {m['d0_rmse_um']:.2f} & {sp_s} & {g_s} \\\\")
    # two-stage
    ts = RUNS / "two_stage_d64L4_bestmean" / "metrics.json"
    if ts.exists():
        m = json.loads(ts.read_text())
        sp = m.get("sigma_d0_spearman")
        bb = m.get("backbone_run", "best mean")
        bb_tex = bb.replace("_", r"\_")
        lines.append(f"TR 64$\\times$4 two-stage ($\\sigma$ post-hoc) & {m['d0_med_um']:.2f} & "
                     f"{m['d0_p99_um']:.1f} & {m['d0_rmse_um']:.2f} & {sp:.2f} & {m['gate25_kept_rmse_um']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tables" / "loss.tex").write_text("\n".join(lines))

    # ------------------------------------------------ ablations table
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"variant (64$\times$4 hetero s42) & med [$\mu$m] & p99 [$\mu$m] & RMSE [$\mu$m] & $r$ \\",
             r"\midrule"]
    for label, filt in (
        ("full model", lambda c: c.get("pooling", "cls") == "cls" and c.get("use_pos", True) and c.get("use_mask", True)),
        ("no positional emb.", lambda c: not c.get("use_pos", True)),
        ("mean pooling", lambda c: c.get("pooling") == "mean"),
        ("no attention mask", lambda c: not c.get("use_mask", True)),
    ):
        found = False
        for m in runs:
            c = m["config"]
            if (c["d_model"] == 64 and c["n_layers"] == 4 and c["hetero"]
                    and c["seed"] == 42 and filt(c)):
                lines.append(f"{label} & {m['d0_med_um']:.2f} & {m['d0_p99_um']:.1f} & "
                             f"{m['d0_rmse_um']:.2f} & {m['d0_r']:.3f} \\\\")
                found = True
                break
        if not found:
            lines.append(f"{label} & --- & --- & --- & --- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tables" / "ablations.tex").write_text("\n".join(lines))

    # ------------------------------------------------ XGB table
    xgb_path = HERE / "xgb_tr_results.json"
    if xgb_path.exists():
        r = json.loads(xgb_path.read_text())
        lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"method & d0 med [$\mu$m] & d0 p99 [$\mu$m] & d0 RMSE & phi med [mrad] \\",
                 r"\midrule"]
        labels = {"fastfit": "FastFit", "xgb25x3": "XGB 25$\\times$3",
                  "nn_part3": "NN 256$\\times$128 (part 3)",
                  "transformer": "Transformer", "hybridA(tr+xgb)": "hybrid A (TR + XGB)"}
        # baselines once (identical across both exports)
        for k in ("fastfit", "xgb25x3", "nn_part3"):
            v = r["hetero"]["methods"][k]["clean_prompt"]
            lines.append(f"{labels[k]} & {v['d0_med']:.2f} & {v['d0_p99']:.1f} & "
                         f"{v['d0_rmse']:.2f} & {v['phi_med']:.3f} \\\\")
        lines.append(r"\midrule")
        for tag, lab in (("hetero", "best TR hetero"), ("mean", "best TR mean-only")):
            if tag not in r:
                continue
            meth = r[tag]["methods"]
            run = r[tag].get("tr_run", "").replace("_", r"\_")
            v = meth["transformer"]["clean_prompt"]
            lines.append(f"{lab} ({run}) & {v['d0_med']:.2f} & {v['d0_p99']:.1f} & "
                         f"{v['d0_rmse']:.2f} & {v['phi_med']:.3f} \\\\")
            v = meth["hybridA(tr+xgb)"]["clean_prompt"]
            lines.append(f"\\quad + XGB hybrid A & {v['d0_med']:.2f} & {v['d0_p99']:.1f} & "
                         f"{v['d0_rmse']:.2f} & {v['phi_med']:.3f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / "tables" / "xgb.tex").write_text("\n".join(lines))

    # ------------------------------------------------ scaling plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    # MLP reference
    ax.scatter([43402], [12.07], marker="s", s=70, c="k", label="MLP 256x128 hetero (part 2)", zorder=5)
    het = [(m["n_params"], m["d0_rmse_um"], m["config"]["seed"], f"d{m['config']['d_model']}L{m['config']['n_layers']}")
           for m in runs if m["config"]["hetero"] and m["config"].get("pooling", "cls") == "cls"
           and m["config"].get("use_pos", True) and m["config"].get("use_mask", True)
           and m["config"]["seed"] in (42, 1337)]
    for p, rm, sd, lab in het:
        ax.scatter([p], [rm], s=45,
                   c="tab:blue" if sd == 42 else "tab:orange", alpha=.85)
    seed42 = [(p, rm) for p, rm, sd, _ in het if sd == 42]
    seed42.sort()
    if seed42:
        ax.plot([p for p, _ in seed42], [r for _, r in seed42], "-", c="tab:blue", alpha=.5)
    # annotate
    seen = set()
    for p, rm, sd, lab in het:
        if lab not in seen and sd == 42:
            ax.annotate(lab, (p, rm), textcoords="offset points", xytext=(6, 4), fontsize=8)
            seen.add(lab)
    ax.set_xscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel(r"$d_0$ RMSE [$\mu$m]")
    ax.set_title("Transformer scaling vs MLP (hetero, seed 42 / 1337)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "scaling.png", dpi=150)

    # ------------------------------------------------ per-band plot (best TR vs MLP vs FastFit)
    # use band_table from the best hetero run + part-2 band tables
    fig, ax = plt.subplots(figsize=(7, 4))
    bands = ["barrel", "transition", "endcap"]
    # MLP band table from runs_full
    try:
        mlp = json.loads((HERE.parent / "runs_full" / "global_hetero_256x128" / "metrics.json").read_text())
        mlp_bt = {r["band"]: r for r in mlp["band_table"]}
        ax.plot(bands, [mlp_bt[b]["pca_dxy_rmse"] * 1e4 for b in bands], "o-", label="MLP 256x128 (part 2)")
    except FileNotFoundError:
        pass
    best = min((m for m in runs if m["config"]["hetero"] and m["config"]["seed"] == 42),
               key=lambda m: m["d0_rmse_um"], default=None)
    if best is not None:
        bt = {r["band"]: r for r in best["band_table"]}
        ax.plot(bands, [bt[b]["pca_dxy_rmse"] * 1e4 for b in bands], "s-", label=f"best TR ({best['_dir']})")
    # FastFit from runs_full baselines
    try:
        base = json.loads((HERE.parent / "runs_full" / "baselines" / "metrics.json").read_text())
        fbt = {r["band"]: r for r in base["fastfit"]["band_table"]}
        ax.plot(bands, [fbt[b]["pca_dxy_rmse"] * 1e4 for b in bands], "^--", label="FastFit")
    except FileNotFoundError:
        pass
    ax.set_ylabel(r"$d_0$ RMSE [$\mu$m]")
    ax.set_title("Per-band d0: transformer vs MLP vs FastFit")
    ax.legend(frameon=False)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "bands.png", dpi=150)

    # ------------------------------------------------ med/p99 comparison plot
    # the honest picture: typical-track med + tail p99 (RMSE is dominated by
    # a handful of endcap blowups for the transformer)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    entries = []  # (label, med, p99, rmse, color)
    entries.append(("FastFit", 23.68, 808.9, 177.62, "tab:gray"))
    entries.append(("MLP 256x128 (part 2)", 6.81, 23.8, 12.07, "k"))
    entries.append(("TR d16xL2 hetero s42", 5.39, 23.7, 36.88, "tab:blue"))
    entries.append(("TR 64x4 mean s7777 + warmup", 6.08, 31.7, 12.31, "tab:green"))
    entries.append(("TR 64x4 mean s7777 + warmup + XGB hybrid", 5.62, 28.2, 11.01, "tab:red"))
    labels = [e[0] for e in entries]
    for ax_i, (idx, ttl) in enumerate(zip((1, 2), ("median $|d_0|$ error", "p99 $|d_0|$ error"))):
        vals = [e[idx] for e in entries]
        colors = [e[4] for e in entries]
        axes[ax_i].barh(range(len(entries)), vals, color=colors, alpha=.85)
        axes[ax_i].set_yticks(range(len(entries)))
        axes[ax_i].set_yticklabels(labels if ax_i == 0 else [], fontsize=8)
        axes[ax_i].set_xlabel(r"$\mu$m")
        axes[ax_i].set_title(ttl, fontsize=10)
        axes[ax_i].grid(alpha=.3, axis="x")
        for i, v in enumerate(vals):
            axes[ax_i].text(v, i, f" {v:.1f}", va="center", fontsize=8)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "medp99.png", dpi=150)

    print("tables + plots written to", OUT)


if __name__ == "__main__":
    main()
