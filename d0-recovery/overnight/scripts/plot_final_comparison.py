"""Final comparison plot: circle fit vs plain ML (raw features) vs boosted ML
(circle-fit params as extra features) — Pearson r(dxy) vs radius cutoff, with
the statistical-noise floor marked so "unlearnable" has a precise definition:
|r| below ~2 standard errors (SE = 1/sqrt(n-3)) is indistinguishable from 0.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE, "results")
PLOTS_DIR = os.path.join(BASE, "plots")


def main():
    plain = pd.read_csv(os.path.join(RESULTS_DIR, "dxy_correlation_vs_cutoff.csv"))
    boosted = pd.read_csv(os.path.join(RESULTS_DIR, "ml_circlefit_boosted_results.csv"))
    boosted = boosted.rename(columns={"method": "method"})

    fig, ax = plt.subplots(figsize=(9, 6))

    circle = plain[plain.method == "circle_fit"].sort_values("cutoff_cm")
    ax.plot(circle["cutoff_cm"], circle["pearson_r"], marker="o", label="circle_fit (baseline)", color="tab:blue", linewidth=2)

    best_plain_ml = plain[plain.method.isin(["hist_gbm", "random_forest", "linear", "ridge", "mlp_128_128_64"])]
    for method, g in best_plain_ml.groupby("method"):
        g = g.sort_values("cutoff_cm")
        ax.plot(g["cutoff_cm"], g["pearson_r"], marker=".", linestyle=":", alpha=0.5, label=f"{method} (raw features)")

    hgb = boosted[boosted.method == "hist_gbm_boosted"].sort_values("cutoff_cm")
    ax.plot(hgb["cutoff_cm"], hgb["pearson_r"], marker="s", label="hist_gbm_boosted (Kasa params as features)", color="tab:red", linewidth=2)

    resid = boosted[boosted.method == "residual_hist_gbm"].sort_values("cutoff_cm")
    ax.plot(resid["cutoff_cm"], resid["pearson_r"], marker="^", label="residual_hist_gbm (raw features only)", color="tab:orange", linewidth=1.2)

    kf = pd.read_csv(os.path.join(RESULTS_DIR, "kalman_circle_fit_results.csv")).sort_values("cutoff_cm")
    ax.plot(kf["cutoff_cm"], kf["pearson_r_dxy"], marker="D", label="Kalman filter (tuned, alone)", color="tab:green", linewidth=2)

    kfb = pd.read_csv(os.path.join(RESULTS_DIR, "kf_boosted_results.csv")).sort_values("cutoff_cm")
    ax.plot(kfb["cutoff_cm"], kfb["pearson_r_dxy"], marker="*", markersize=12, label="KF + Kasa + boosted (best)", color="black", linewidth=3)

    n = 4502
    se = 1.0 / (n - 3) ** 0.5
    ax.axhspan(-2 * se, 2 * se, color="gray", alpha=0.2, label="noise floor (|r| < 2 SE)")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axvline(19.5, color="gray", linestyle="--", linewidth=1)
    ax.text(19.5, -0.05, " outer-only", rotation=90, fontsize=7, va="top")
    ax.axvline(77.35, color="crimson", linestyle="--", linewidth=1)
    ax.text(77.35, -0.05, " <3 hits", rotation=90, fontsize=7, va="top", color="crimson")

    ax.set_xlabel("radius cutoff (cm) — hits below this radius excluded")
    ax.set_ylabel("Pearson r(predicted dxy, true dxy)")
    ax.set_title("d0 learnability vs radius cutoff: circle fit vs plain ML vs boosted ML")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()

    out_path = os.path.join(PLOTS_DIR, "final_learnability_comparison.png")
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")

    # print the exact boundary
    print(f"\nnoise floor (2 SE, n={n}): +/-{2*se:.4f}")
    print(hgb[["cutoff_cm", "pearson_r"]].to_string(index=False))


if __name__ == "__main__":
    main()
