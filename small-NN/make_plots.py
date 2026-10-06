"""Make all summary figures + LaTeX table fragments from sweep results.

Figures (kept minimal per the study brief):
  1. size_vs_performance.pdf  — d0 SD and Pearson r vs parameter count
  2. resolution_vs_eta.pdf    — 5 pT panels, SD vs |eta| for the key methods
  3. quantization.pdf         — SD by precision for representative sizes
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"
QUANT_DIR = HERE / "quantize"
PLOTS_DIR = HERE / "summary" / "plots"
TABLES_DIR = HERE / "summary" / "tables"

PT_LABELS = ("0-30", "30-65", "65-100", "100-135", ">=135")       # data labels (pipeline)
PT_DISPLAY = ("0-30", "30-65", "65-100", "100-135", "$\\geq$135")  # panel titles
PT_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55D00")

plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.linestyle": ":",
    "grid.alpha": 0.6, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False, "axes.axisbelow": True,
})


def load_all_runs():
    rows = []
    for metrics_file in sorted(RUNS_DIR.glob("*/metrics.json")):
        name = metrics_file.parent.name
        m = json.loads(metrics_file.read_text())
        if "final" not in m:
            continue
        for state in ("final", "best_val"):
            r = dict(m[state])
            r["run"] = name
            r["state"] = state
            loss_type, arch = name.split("_", 1)
            r["loss_type"] = loss_type
            r["arch"] = arch
            r["hidden_layers"] = [int(h) for h in arch.split("x")]
            r["depth"] = len(r["hidden_layers"])
            r["width"] = r["hidden_layers"][0]
            rows.append(r)
    return pd.DataFrame(rows)


def get_baselines():
    b = json.loads((RUNS_DIR / "baselines" / "metrics.json").read_text())
    return b["fastfit"], b["zero"]


# ---------------------------------------------------------------------------

def load_seed_points():
    """Extra seed replicates from runs_seeds/ (final states only)."""
    rows = []
    seeds_dir = HERE / "runs_seeds"
    if not seeds_dir.exists():
        return pd.DataFrame(rows)
    for metrics_file in sorted(seeds_dir.glob("*/metrics.json")):
        m = json.loads(metrics_file.read_text())
        r = dict(m["final"])
        name = metrics_file.parent.name
        base, seed = name.rsplit("_s", 1)
        r["run"] = base
        r["seed"] = int(seed)
        loss_type, arch = base.split("_", 1)
        r["loss_type"] = loss_type
        rows.append(r)
    return pd.DataFrame(rows)


def plot_size_vs_performance(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
    fast, zero = get_baselines()
    final = df[df.state == "final"]
    seeds = load_seed_points()

    for ax, ycol, ylabel in (
        (axes[0], "d0_sd_um", r"$d_0$ residual SD [$\mu$m]"),
        (axes[1], "d0_r", r"Pearson $r$ with true $d_0$"),
    ):
        # seed replicates as light dots
        if len(seeds):
            for loss_type, color in (("hetero", "#0072B2"), ("homo", "#D55D00")):
                sub = seeds[seeds.loss_type == loss_type]
                ax.plot(sub.n_params, sub[ycol], marker="o", ms=2.0, lw=0,
                        color=color, alpha=0.30)
        for loss_type, color, marker in (("hetero", "#0072B2", "o"), ("homo", "#D55D00", "s")):
            sub = final[final.loss_type == loss_type].sort_values("n_params")
            label = "heteroscedastic (NLL)" if loss_type == "hetero" else "homoscedastic (MSE)"
            ax.plot(sub.n_params, sub[ycol], marker=marker, ms=3.5, lw=1.1, color=color,
                    alpha=0.85, label=label)
        if ycol == "d0_sd_um":
            ax.axhline(fast["d0_sd_um"], color="k", ls="--", lw=0.9)
            ax.text(0.98, fast["d0_sd_um"] * 1.12, "FastFit (LS)", ha="right", fontsize=7)
            ax.axhline(zero["d0_sd_um"], color="gray", ls=":", lw=0.9)
            ax.text(0.98, zero["d0_sd_um"] * 0.80, "predict $d_0=0$", ha="right", fontsize=7, color="gray")
        ax.set_xscale("log")
        if ycol == "d0_sd_um":
            ax.set_yscale("log")
        ax.set_xlabel("parameters")
        ax.set_ylabel(ylabel)

    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(r"$d_0$ correction quality vs. network size (validation, 4502 tracks;"
                 "\n dark: seed 42, light: 3 more seeds)", fontsize=9, y=1.04)
    fig.savefig(PLOTS_DIR / "size_vs_performance.pdf")
    fig.savefig(PLOTS_DIR / "size_vs_performance.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------

def plot_resolution_vs_eta(methods):
    """methods: list of (label, csv_path, color, linestyle). 5 pT panels."""
    fig, axes = plt.subplots(1, 5, figsize=(9.6, 2.5), sharey=True)
    _, zero = get_baselines()

    for pt_i, ax in enumerate(axes):
        for label, csv_path, color, ls in methods:
            df = pd.read_csv(csv_path)
            sub = df[df.pt_label == PT_LABELS[pt_i]]
            if len(sub) == 0:
                continue
            x = (sub.abs_eta_low + sub.abs_eta_high) / 2
            ax.errorbar(x, sub.sigma_um,
                        yerr=[sub.sigma_um - sub.bootstrap_16_um, sub.bootstrap_84_um - sub.sigma_um],
                        color=color, ls=ls, lw=1.3, marker="o", ms=2.5, capsize=1.5,
                        label=label, alpha=0.9)
        ax.axhline(zero["d0_sd_um"], color="gray", ls=":", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1, 700)
        ax.set_xlim(0, 1)
        ax.set_xlabel(r"true $|\eta|$")
        ax.axvspan(0.9, 1.0, color="0.9", zorder=0)
        ax.set_title(PT_DISPLAY[pt_i] + " GeV", fontsize=8)
        ax.tick_params(labelsize=7)

    axes[0].set_ylabel(r"$d_0$ residual SD [$\mu$m]")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.savefig(PLOTS_DIR / "resolution_vs_eta.pdf")
    fig.savefig(PLOTS_DIR / "resolution_vs_eta.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------

def plot_quantization():
    results = json.loads((QUANT_DIR / "results.json").read_text())
    names = [n for n in results if "fp32" in results[n]]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    precisions = ("fp32", "fp16", "int8_ptq", "int8_qat", "w_int8", "w_int12", "w_int16")
    prec_labels = ("FP32", "FP16", "INT8\nfull", "INT8\nQAT", "INT8\nweights", "INT12\nweights", "INT16\nweights")
    width = 0.8 / len(names)
    for ax, metric, ylabel in ((axes[0], "d0_sd_um", r"$d_0$ residual SD [$\mu$m]"),
                               (axes[1], "d0_r", r"Pearson $r$")):
        for i, name in enumerate(names):
            vals = [results[name].get(p, {}).get(metric, np.nan) for p in precisions]
            params = results[name]["n_params"]
            lt = results[name]["loss_type"][:4]
            short = f"{lt}. {params//1000}k" if params >= 1000 else f"{lt}. {params}"
            ax.bar(np.arange(len(precisions)) + (i - len(names)/2 + 0.5) * width,
                   vals, width=width * 0.92, label=short)
        ax.set_xticks(range(len(precisions)))
        ax.set_xticklabels(prec_labels, fontsize=6.5)
        ax.set_ylabel(ylabel)
        if metric == "d0_sd_um":
            ax.set_yscale("log")
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("Quantization effect by model size (final models, validation)", fontsize=9, y=1.02)
    fig.savefig(PLOTS_DIR / "quantization.pdf")
    fig.savefig(PLOTS_DIR / "quantization.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------

def write_tables(df: pd.DataFrame):
    """LaTeX-ready table fragments for the summary."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    final = df[df.state == "final"].copy()
    final = final.sort_values(["loss_type", "n_params"])

    cols = ["loss_type", "hidden_layers", "n_params", "n_macs",
            "d0_sd_um", "d0_mae_um", "d0_r", "best_epoch"]
    out = final[cols].copy()
    out["hidden_layers"] = out.hidden_layers.apply(lambda h: "/".join(str(x) for x in h))
    out["loss_type"] = out.loss_type.map({"hetero": "hetero", "homo": "homo"})
    out["bytes_fp32"] = out.n_params * 4
    out["bytes_int8"] = out.n_params
    out.round({"d0_sd_um": 2, "d0_mae_um": 2, "d0_r": 3})
    out.to_csv(TABLES_DIR / "sweep_results.csv", index=False)

    # ---- headline table: FastFit, zero, canonical, best small ----
    fast, zero = get_baselines()
    hetero = final[final.loss_type == "hetero"]
    homo = final[final.loss_type == "homo"]
    canon = hetero[hetero.n_params > 400000].iloc[0]
    best_small_h = hetero[hetero.n_params < 100000].sort_values("d0_sd_um").iloc[0]
    best_small_m = homo[homo.n_params < 100000].sort_values("d0_sd_um").iloc[0]

    def fmt_layers(h):
        return "/".join(str(x) for x in h)

    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & Params & MACs & SD [$\mu$m] & MAE [$\mu$m] & $r$ \\",
        r"\midrule",
        rf"FastFit (LS circle) & 0 & 0 & {fast['d0_sd_um']:.2f} & {fast['d0_mae_um']:.2f} & {fast['d0_r']:.3f} \\",
        rf"Predict $d_0=0$ & 0 & 0 & {zero['d0_sd_um']:.2f} & {zero['d0_mae_um']:.2f} & {zero['d0_r']:.3f} \\",
        r"\midrule",
    ]
    head_rows = [
        ("Hetero " + fmt_layers(canon["hidden_layers"]) + r" (canonical)", canon),
        ("Hetero " + fmt_layers(best_small_h["hidden_layers"]) + r" (best $<$100k)", best_small_h),
        ("Homo " + fmt_layers(best_small_m["hidden_layers"]) + r" (best $<$100k)", best_small_m),
    ]
    for label, row in head_rows:
        lines.append(
            rf"{label} & {row['n_params']:,} & {row['n_macs']:,} & "
            rf"{row['d0_sd_um']:.2f} & {row['d0_mae_um']:.2f} & {row['d0_r']:.3f} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES_DIR / "headline.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---- seed-variance table ----
    seeds_rows = []
    for _, row in final[final.loss_type == "hetero"].iterrows():
        arch = "/".join(str(h) for h in row["hidden_layers"])
        sds = [row["d0_sd_um"]]
        rs = [row["d0_r"]]
        for sd_dir in sorted((HERE / "runs_seeds").glob(f"{row['run']}_s*")):
            mm = json.loads((sd_dir / "metrics.json").read_text())["final"]
            sds.append(mm["d0_sd_um"])
            rs.append(mm["d0_r"])
        if len(sds) < 2:
            continue
        seeds_rows.append({
            "arch": arch, "n_params": row["n_params"], "n_seeds": len(sds),
            "sd_min": min(sds), "sd_mean": float(np.mean(sds)), "sd_max": max(sds),
            "r_best": max(rs),
        })
    if seeds_rows:
        seeds_df = pd.DataFrame(seeds_rows).sort_values("n_params")
        seeds_df.to_csv(TABLES_DIR / "seed_variance.csv", index=False)
        lines = [
            r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Layers & Params & SD min & SD mean & SD max & best $r$ \\",
            r"\midrule",
        ]
        for _, row in seeds_df.iterrows():
            lines.append(
                rf"{row['arch']} & {row['n_params']:,} & {row['sd_min']:.2f} & "
                rf"{row['sd_mean']:.2f} & {row['sd_max']:.2f} & {row['r_best']:.3f} \\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TABLES_DIR / "seed_variance.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---- full sweep table ----
    lines = [
        r"\begin{tabular}{llrrrrr}", r"\toprule",
        r"Loss & Layers & Params & MACs & SD [$\mu$m] & MAE [$\mu$m] & $r$ \\",
        r"\midrule",
    ]
    for _, row in final.iterrows():
        lines.append(
            rf"{row['loss_type']} & {fmt_layers(row['hidden_layers'])} & {row['n_params']:,} & "
            rf"{row['n_macs']:,} & {row['d0_sd_um']:.2f} & {row['d0_mae_um']:.2f} & {row['d0_r']:.3f} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES_DIR / "sweep_full.tex").write_text("\n".join(lines), encoding="utf-8")

    # ---- quantization table ----
    if (QUANT_DIR / "results.json").exists():
        q = json.loads((QUANT_DIR / "results.json").read_text())
        rows = []
        for name, entry in q.items():
            for prec in ("fp32", "fp16", "int8_ptq", "int8_qat", "w_int8", "w_int12", "w_int16"):
                if prec not in entry or "d0_sd_um" not in entry[prec]:
                    continue
                rows.append({
                    "run": name, "n_params": entry["n_params"],
                    "precision": prec,
                    "d0_sd_um": entry[prec]["d0_sd_um"],
                    "d0_mae_um": entry[prec]["d0_mae_um"],
                    "d0_r": entry[prec]["d0_r"],
                })
        pd.DataFrame(rows).to_csv(TABLES_DIR / "quantization_results.csv", index=False)

        prec_label = {"fp32": "FP32", "fp16": "FP16", "int8_ptq": "INT8 full (PTQ)",
                      "int8_qat": "INT8 full (QAT)", "w_int8": "INT8 weights",
                      "w_int12": "INT12 weights", "w_int16": "INT16 weights"}
        prec_order = ["fp32", "fp16", "int8_ptq", "int8_qat", "w_int8", "w_int12", "w_int16"]
        lines = [
            r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Model & Params & Precision & SD [$\mu$m] & MAE [$\mu$m] & $r$ \\",
            r"\midrule",
        ]
        cur = None
        for row in sorted(rows, key=lambda r: (r["run"], prec_order.index(r["precision"]))):
            first = row["run"] != cur
            if first and cur is not None:
                lines.append(r"\addlinespace")
            cur = row["run"]
            lines.append(
                rf"{row['run'].replace('_',' ')} & {row['n_params']:,} & {prec_label[row['precision']]} & "
                rf"{row['d0_sd_um']:.2f} & {row['d0_mae_um']:.2f} & {row['d0_r']:.3f} \\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TABLES_DIR / "quantization.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_all_runs()
    print(f"loaded {len(df)} run-states from {df.run.nunique()} runs")

    plot_size_vs_performance(df)

    # resolution vs eta: FastFit, canonical-size NN, and the 43k champion
    methods = [
        ("FastFit (LS)", RUNS_DIR / "baselines" / "fastfit_d0_resolution_vs_eta.csv", "k", "--"),
        ("NN 415k (canonical)", RUNS_DIR / "hetero_512x512x256" / "d0_resolution_vs_eta.csv", "#0072B2", "-"),
        ("NN 43k (256/128)", RUNS_DIR / "hetero_256x128" / "d0_resolution_vs_eta.csv", "#D55D00", "-"),
        ("NN 2.5k (32/32)", RUNS_DIR / "hetero_32x32" / "d0_resolution_vs_eta.csv", "#009E73", "-"),
    ]
    plot_resolution_vs_eta(methods)

    if (QUANT_DIR / "results.json").exists():
        plot_quantization()
    write_tables(df)
    print("plots + tables written to summary/", flush=True)


if __name__ == "__main__":
    main()
