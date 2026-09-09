"""ROC curves and score-separation histograms for the displaced-vs-prompt
triage classifier — the classification-side equivalent of the scatter/
binned-trend plots built for the regression study. Saved to
plots/displaced_triage/ rather than the flat plots/ dir since this is a
distinct sub-analysis (triage, not point-estimate regression).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE, "results")
PLOTS_DIR = os.path.join(BASE, "plots", "displaced_triage")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    data = np.load(os.path.join(RESULTS_DIR, "displaced_classifier_scores.npz"))
    labels = data["labels_val"]
    cutoffs = data["cutoffs"]
    show_cutoffs = [c for c in cutoffs if round(c, 2) in {0.0, 19.5, 44.39, 60.34, 77.35, 97.15}]

    # --- ROC curves ---
    fig, axes = plt.subplots(1, len(show_cutoffs), figsize=(3.2 * len(show_cutoffs), 3.6), sharey=True)
    for ax, cutoff in zip(axes, show_cutoffs):
        free_scores = data[f"free_cutoff_{cutoff:.4f}"]
        boosted_scores = data[f"boosted_cutoff_{cutoff:.4f}"]
        fpr_f, tpr_f, _ = roc_curve(labels, free_scores)
        fpr_b, tpr_b, _ = roc_curve(labels, boosted_scores)
        auc_f = roc_auc_score(labels, free_scores)
        auc_b = roc_auc_score(labels, boosted_scores)
        ax.plot(fpr_f, tpr_f, color="tab:blue", label=f"free (AUC={auc_f:.3f})")
        ax.plot(fpr_b, tpr_b, color="tab:red", linewidth=2, label=f"boosted (AUC={auc_b:.3f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(f"cutoff={cutoff:.1f}cm", fontsize=9)
        ax.set_xlabel("false positive rate", fontsize=8)
        ax.legend(fontsize=6, loc="lower right")
    axes[0].set_ylabel("true positive rate", fontsize=8)
    fig.suptitle("ROC curves: displaced-vs-prompt triage, by radius cutoff", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    roc_path = os.path.join(PLOTS_DIR, "roc_curves_by_cutoff.png")
    fig.savefig(roc_path, dpi=150)
    print(f"Wrote {roc_path}")

    # --- score separation histograms (boosted classifier only) ---
    fig2, axes2 = plt.subplots(1, len(show_cutoffs), figsize=(3.2 * len(show_cutoffs), 3.6), sharex=True)
    for ax, cutoff in zip(axes2, show_cutoffs):
        boosted_scores = data[f"boosted_cutoff_{cutoff:.4f}"]
        prompt_scores = boosted_scores[labels == 0]
        disp_scores = boosted_scores[labels == 1]
        bins = np.linspace(0, 1, 30)
        ax.hist(prompt_scores, bins=bins, alpha=0.6, label="prompt (true)", color="tab:blue", density=True)
        ax.hist(disp_scores, bins=bins, alpha=0.6, label="displaced (true)", color="tab:red", density=True)
        ax.set_title(f"cutoff={cutoff:.1f}cm", fontsize=9)
        ax.set_xlabel("classifier score P(displaced)", fontsize=8)
        ax.legend(fontsize=6)
    axes2[0].set_ylabel("density", fontsize=8)
    fig2.suptitle("Boosted classifier score separation: prompt vs displaced, by radius cutoff", fontsize=11)
    fig2.tight_layout(rect=[0, 0, 1, 0.93])
    hist_path = os.path.join(PLOTS_DIR, "score_separation_by_cutoff.png")
    fig2.savefig(hist_path, dpi=150)
    print(f"Wrote {hist_path}")


if __name__ == "__main__":
    main()
