"""ROC-AUC vs radius cutoff for the displaced-vs-prompt triage task —
free (|circle_fit dxy|) baseline vs boosted classifier, with the
random-chance floor (AUC=0.5) and the same 2SE noise band logic used for
the regression correlation plots.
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
    df = pd.read_csv(os.path.join(RESULTS_DIR, "displaced_classifier_auc_vs_cutoff.csv"))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(df["cutoff_cm"], df["auc_free_baseline"], marker="o", label="free baseline (|circle_fit dxy| threshold)", color="tab:blue")
    ax.plot(df["cutoff_cm"], df["auc_boosted_classifier"], marker="s", label="boosted classifier (hits + circle-fit params)", color="tab:red", linewidth=2.5)
    ax.axhline(0.5, color="black", linewidth=1, linestyle="--", label="chance (AUC=0.5)")
    ax.axvline(19.5, color="gray", linestyle="--", linewidth=1)
    ax.text(19.5, 0.52, " outer-only", rotation=90, fontsize=7, va="bottom")
    ax.axvline(77.35, color="crimson", linestyle="--", linewidth=1)
    ax.text(77.35, 0.52, " <3 hits", rotation=90, fontsize=7, va="bottom", color="crimson")

    ax.set_xlabel("radius cutoff (cm) — hits below this radius excluded")
    ax.set_ylabel("ROC-AUC (displaced vs prompt)")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Displaced-vs-prompt triage: ROC-AUC vs radius cutoff\ninjected displacement 100um-2mm log-uniform")
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = os.path.join(PLOTS_DIR, "displaced_classifier_auc.png")
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
