"""Apply an actual threshold to actual validation tracks and show the real
keep/discard calls — a confusion matrix and concrete example rows, not just
aggregate AUC/ROC numbers. Reuses the saved classifier scores; rebuilds the
same track order used in train_displaced_classifier.py to recover each
score's (event, sim_idx, true label, true |dxy|) for display.
"""
import os

import numpy as np
import pandas as pd

import common

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")
DXY_IDX = 3
SYNTHETIC_SIM_IDX_OFFSET = 1_000_000

# thresholds picked earlier at a 1% false-positive budget (boosted classifier)
CHOSEN_THRESHOLDS = {19.499369487691943: 0.83, 60.33660730059569: 0.91}


def rebuild_val_track_info():
    prompt_hits = common.load_clean_hits()
    prompt_tracks = common.build_track_table(prompt_hits)
    train_idx, val_idx = common.get_or_make_split(len(prompt_tracks))
    prompt_split = np.full(len(prompt_tracks), "train", dtype=object)
    prompt_split[val_idx] = "val"
    prompt_key_to_split = {(t["event"], t["sim_idx"]): prompt_split[i] for i, t in enumerate(prompt_tracks)}

    displaced_hits = pd.read_csv(os.path.join(DATA_DIR, "displaced_hits_long.csv"))
    displaced_tracks = common.build_track_table(displaced_hits)
    displaced_split = np.array(
        [prompt_key_to_split.get((t["event"], int(t["sim_idx"]) - SYNTHETIC_SIM_IDX_OFFSET), "train") for t in displaced_tracks],
        dtype=object,
    )

    all_tracks = prompt_tracks + displaced_tracks
    labels = np.concatenate([np.zeros(len(prompt_tracks)), np.ones(len(displaced_tracks))])
    split = np.concatenate([prompt_split, displaced_split])
    is_val = split == "val"

    val_info = pd.DataFrame(
        {
            "event": [t["event"] for t in all_tracks],
            "sim_idx": [t["sim_idx"] for t in all_tracks],
            "true_label": labels,
            "true_abs_dxy_um": [abs(t["targets"][DXY_IDX]) * 1e4 for t in all_tracks],
        }
    )[is_val].reset_index(drop=True)
    return val_info


def main():
    scores = np.load(os.path.join(RESULTS_DIR, "displaced_classifier_scores.npz"))
    val_info = rebuild_val_track_info()
    rng = np.random.RandomState(7)

    for cutoff, threshold in CHOSEN_THRESHOLDS.items():
        key = f"{cutoff:.4f}"
        boosted_scores = scores[f"boosted_cutoff_{key}"]
        df = val_info.copy()
        df["score"] = boosted_scores
        df["decision"] = np.where(df["score"] > threshold, "KEEP (flagged displaced)", "DISCARD (looks prompt)")
        df["truth"] = np.where(df["true_label"] == 1, "actually displaced", "actually prompt")

        tp = ((df.true_label == 1) & (df.score > threshold)).sum()
        fp = ((df.true_label == 0) & (df.score > threshold)).sum()
        tn = ((df.true_label == 0) & (df.score <= threshold)).sum()
        fn = ((df.true_label == 1) & (df.score <= threshold)).sum()

        print(f"\n{'='*70}\ncutoff={cutoff:.1f}cm, threshold={threshold} (chosen for ~1% false-positive rate)\n{'='*70}")
        print(f"n_val = {len(df)} ({(df.true_label==1).sum()} displaced, {(df.true_label==0).sum()} prompt)")
        print("\nConfusion matrix (counts):")
        print(f"                        KEEP (flag)   DISCARD")
        print(f"  actually displaced    {tp:6d}        {fn:6d}   <- {tp}/{tp+fn} real displaced tracks caught")
        print(f"  actually prompt       {fp:6d}        {tn:6d}   <- {fp}/{fp+tn} boring tracks wrongly flagged")

        print("\n10 random example tracks and what we'd actually do with them:")
        sample = df.sample(10, random_state=rng)
        print(
            sample[["event", "sim_idx", "truth", "true_abs_dxy_um", "score", "decision"]]
            .rename(columns={"true_abs_dxy_um": "true_|dxy|_um"})
            .round({"true_|dxy|_um": 1, "score": 3})
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
