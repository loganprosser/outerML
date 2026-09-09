"""Displaced (label=1, synthetic, injected in inject_displaced.py) vs
prompt (label=0, real) track classification, per radius cutoff. Two things
compared:
1. "free baseline" — just threshold |circle_fit predicted dxy|, no training
   beyond the fit itself. ROC-AUC of that single number as a score.
2. "boosted classifier" — HistGradientBoostingClassifier given raw hit
   features + the circle fit's own predicted params (same trick that
   worked for regression).

Train/val split reuses the SAME split as the regression study
(train_val_split.npz) for the prompt tracks, and assigns each displaced
track to the same side as its original (pre-displacement) track — avoids
leaking a track's prompt/displaced twin across train and val.
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import baseline_circle_fit as bcf
import common

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR = os.path.join(BASE, "results")
SEED = 42
DXY_IDX = 3
SYNTHETIC_SIM_IDX_OFFSET = 1_000_000


def sanitize(X):
    X = X.copy()
    for slot in range(X.shape[1] // 5):
        base = slot * 5
        mask = X[:, base + 4] < 0.5
        X[mask, base : base + 4] = 0.0
    return X


def circle_fit_all(tracks, cutoff):
    preds = np.full((len(tracks), 5), np.nan)
    for i, track in enumerate(tracks):
        xs, ys, zs, rs = common.hits_above_cutoff(track, cutoff)
        if len(xs) < 3:
            continue
        try:
            preds[i] = bcf.fit_helix_xyz(np.column_stack([xs, ys, zs]))
        except Exception:
            pass
    return preds


def main():
    prompt_hits = common.load_clean_hits()
    prompt_tracks = common.build_track_table(prompt_hits)
    train_idx, val_idx = common.get_or_make_split(len(prompt_tracks))
    prompt_split = np.full(len(prompt_tracks), "train", dtype=object)
    prompt_split[val_idx] = "val"
    prompt_key_to_split = {
        (t["event"], t["sim_idx"]): prompt_split[i] for i, t in enumerate(prompt_tracks)
    }

    displaced_hits = pd.read_csv(os.path.join(DATA_DIR, "displaced_hits_long.csv"))
    displaced_tracks = common.build_track_table(displaced_hits)
    displaced_split = []
    for t in displaced_tracks:
        orig_key = (t["event"], int(t["sim_idx"]) - SYNTHETIC_SIM_IDX_OFFSET)
        displaced_split.append(prompt_key_to_split.get(orig_key, "train"))
    displaced_split = np.array(displaced_split, dtype=object)

    print(f"prompt tracks: {len(prompt_tracks):,} (train={sum(prompt_split=='train'):,}, val={sum(prompt_split=='val'):,})")
    print(f"displaced tracks: {len(displaced_tracks):,} (train={sum(displaced_split=='train'):,}, val={sum(displaced_split=='val'):,})")

    all_tracks = prompt_tracks + displaced_tracks
    labels = np.concatenate([np.zeros(len(prompt_tracks)), np.ones(len(displaced_tracks))])
    split = np.concatenate([prompt_split, displaced_split])
    is_train = split == "train"
    is_val = split == "val"

    cutoffs = common.load_cutoffs()
    rows = []
    scores_by_cutoff = {}
    labels_val_saved = labels[is_val]
    for cutoff in cutoffs:
        X, y, n_hits = common.make_feature_matrix(all_tracks, cutoff)
        X = sanitize(X)
        circle_pred = circle_fit_all(all_tracks, cutoff)
        circle_valid = np.isfinite(circle_pred).all(axis=1).astype(np.float64).reshape(-1, 1)
        circle_pred_filled = np.nan_to_num(circle_pred, nan=0.0)
        X_boosted = np.hstack([X, circle_pred_filled, circle_valid])

        # free baseline: |circle fit predicted dxy| as a score directly, val split only
        abs_pred_dxy_val = np.abs(circle_pred_filled[is_val, DXY_IDX])
        try:
            auc_free = roc_auc_score(labels[is_val], abs_pred_dxy_val)
        except ValueError:
            auc_free = np.nan

        clf = HistGradientBoostingClassifier(max_depth=6, random_state=SEED)
        clf.fit(X_boosted[is_train], labels[is_train])
        val_scores = clf.predict_proba(X_boosted[is_val])[:, 1]
        auc_boosted = roc_auc_score(labels[is_val], val_scores)

        scores_by_cutoff[f"free_cutoff_{cutoff:.4f}"] = abs_pred_dxy_val
        scores_by_cutoff[f"boosted_cutoff_{cutoff:.4f}"] = val_scores

        rows.append(
            {
                "cutoff_cm": cutoff,
                "n_val": int(is_val.sum()),
                "mean_n_hits_used": float(n_hits[is_val].mean()),
                "auc_free_baseline": auc_free,
                "auc_boosted_classifier": auc_boosted,
            }
        )
        print(f"cutoff={cutoff:7.2f}cm  auc_free={auc_free:.3f}  auc_boosted={auc_boosted:.3f}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "displaced_classifier_auc_vs_cutoff.csv")
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")

    scores_path = os.path.join(OUT_DIR, "displaced_classifier_scores.npz")
    np.savez(scores_path, labels_val=labels_val_saved, cutoffs=np.array(cutoffs), **scores_by_cutoff)
    print(f"Wrote {scores_path}")


if __name__ == "__main__":
    main()
