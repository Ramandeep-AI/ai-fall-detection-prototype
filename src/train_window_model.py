"""Train and evaluate the sequence fall classifier.

Same protocol as train_model.py (GroupKFold by video, frame- and event-level
metrics), but the classifier sees statistics of the last 1.5 s of pose
features instead of a single frame.

Two positive-label policies, selected on the command line:

    python -m src.train_window_model            # "down" (default)
    python -m src.train_window_model motion     # "motion"

"down"   - positive = fall plus 2 s of lying afterwards. Highest sensitivity;
           a deliberate lie-down also raises the alarm.
"motion" - positive = the fall movement only (post-fall lying excluded from
           training). Stays quiet on deliberate lie-downs; detects fewer
           falls when the pose estimator misses the fall motion itself.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

from .features import (DEFAULT_SMOOTHING, FEATURE_NAMES, WINDOW_FEATURE_NAMES,
                       WindowFeaturizer)
from .train_model import event_metrics

ROOT_DIR = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT_DIR / "data" / "processed" / "features.csv"
MODELS_DIR = ROOT_DIR / "models"

N_FOLDS = 5
MOTION_SETTLE_SEC = 0.3  # kept positive just after fall end ("motion" mode)


def label_for(r, policy):
    """Row label under the given policy: 1, 0, or None (excluded)."""
    if r["label"] == "0":
        return 0
    if policy == "down":
        return 1
    f = int(r["frame_idx"]) + 1  # fall_start/end are 1-based
    limit = int(r["fall_end"]) + int(MOTION_SETTLE_SEC * float(r["fps"]))
    return 1 if f <= limit else None  # post-fall lying: excluded


def build_window_dataset(policy):
    """Turn per-frame rows into per-window rows (one per emitting frame).

    Known limitation: features.csv only contains frames where pose detection
    succeeded and the label was not excluded, so the stream fed to
    WindowFeaturizer here has small gaps that the continuous realtime stream
    does not. Window statistics near fall boundaries can therefore differ
    slightly between training and inference. Fixing this requires emitting
    excluded/warm-up rows during preprocessing and retraining.
    """
    with open(FEATURES_FILE) as f:
        rows = list(csv.DictReader(f))
    by_video = defaultdict(list)
    for r in rows:
        by_video[(r["scene"], r["video"])].append(r)

    out_rows, X, y = [], [], []
    for key, vrows in by_video.items():
        vrows.sort(key=lambda r: float(r["t_sec"]))
        fz = WindowFeaturizer()
        for r in vrows:
            base = [float(r[k]) for k in FEATURE_NAMES]
            wf = fz.update(float(r["t_sec"]), base)
            label = label_for(r, policy)
            if wf is not None and label is not None:
                out_rows.append(r)
                X.append(wf)
                y.append(label)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    print(f"[INFO] policy='{policy}': {len(X)} window rows from "
          f"{len({(r['scene'], r['video']) for r in out_rows})} videos, "
          f"fall={int(y.sum())} no_fall={int((y == 0).sum())}")
    return out_rows, X, y


def make_model():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=42, n_jobs=-1)


def main():
    policy = sys.argv[1] if len(sys.argv) > 1 else "down"
    if policy not in ("down", "motion"):
        raise SystemExit(f"Unknown policy '{policy}' (use 'down' or 'motion')")
    model_path = MODELS_DIR / (
        "fall_detector_window.pkl" if policy == "down"
        else "fall_detector_window_motion.pkl")

    rows, X, y = build_window_dataset(policy)
    groups = np.array([f"{r['scene']}/{r['video']}" for r in rows])

    print(f"\n[INFO] {N_FOLDS}-fold cross-validation grouped by video...")
    oof_prob = np.zeros(len(y))
    fold_accs = []
    for k, (tr, te) in enumerate(GroupKFold(N_FOLDS).split(X, y, groups), 1):
        model = make_model().fit(X[tr], y[tr])
        prob = model.predict_proba(X[te])[:, list(model.classes_).index(1)]
        oof_prob[te] = prob
        acc = ((prob > 0.5).astype(int) == y[te]).mean()
        fold_accs.append(acc)
        print(f"  fold {k}: {len(set(groups[te]))} test videos, "
              f"frame accuracy {acc:.3f}")

    pred = (oof_prob > 0.5).astype(int)
    print(f"\n[RESULT] Out-of-fold frame accuracy: {(pred == y).mean():.3f} "
          f"(folds: {', '.join(f'{a:.3f}' for a in fold_accs)})")
    print("\nClassification report (out-of-fold, window level):")
    print(classification_report(y, pred, target_names=["no_fall", "fall"]))
    print("Confusion matrix:")
    print(confusion_matrix(y, pred))

    event_metrics(rows, oof_prob)

    print("\n[INFO] Training final window model on all data...")
    final = make_model().fit(X, y)
    top = sorted(zip(WINDOW_FEATURE_NAMES, final.feature_importances_),
                 key=lambda x: -x[1])[:10]
    for name, imp in top:
        print(f"  importance {name:24s} {imp:.3f}")

    bundle = {
        "type": "window",
        "label_policy": policy,
        "model": final,
        "feature_names": WINDOW_FEATURE_NAMES,
        "smoothing": DEFAULT_SMOOTHING,
        "n_videos": len(set(groups)),
        "n_rows": len(rows),
    }
    joblib.dump(bundle, model_path)
    print(f"\n[OK] Saved window model bundle ({policy}) to {model_path}")


if __name__ == "__main__":
    main()
