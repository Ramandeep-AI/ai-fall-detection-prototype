"""Train and evaluate the per-frame fall classifier.

Evaluation uses GroupKFold split by video (no video contributes frames to
both train and test) and reports:
  - frame-level metrics from out-of-fold predictions
  - event-level metrics: whether the smoothed alarm fires during each fall
    window, and whether it fires spuriously on no-fall footage (simulating
    the realtime vote smoothing on out-of-fold probabilities)

The final model is trained on all data and saved as a bundle together with
the feature names and smoothing configuration so realtime inference stays
in sync with training.
"""
import csv
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

from .features import DEFAULT_SMOOTHING, FEATURE_NAMES, VoteSmoother

ROOT_DIR = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT_DIR / "data" / "processed" / "features.csv"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODELS_DIR / "fall_detector_frame.pkl"

N_FOLDS = 5
DETECT_MARGIN_SEC = 3.0  # alarm within [fall_start, fall_end + margin] counts


def load_dataset():
    with open(FEATURES_FILE) as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[k]) for k in FEATURE_NAMES] for r in rows], np.float32)
    y = np.array([int(r["label"]) for r in rows])
    n_videos = len({(r["scene"], r["video"]) for r in rows})
    print(f"[INFO] {len(rows)} rows, {n_videos} videos, "
          f"fall={int(y.sum())} no_fall={int((y == 0).sum())}")
    return rows, X, y


def make_model():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=42, n_jobs=-1)


def event_metrics(rows, oof_prob):
    """Simulate the realtime vote smoothing per video on out-of-fold probs."""
    by_video = defaultdict(list)
    for r, p in zip(rows, oof_prob):
        by_video[(r["scene"], r["video"])].append(r | {"prob": p})

    detected, missed, latencies = 0, [], []
    fa_videos, prefall_fa = 0, 0
    for key, vrows in by_video.items():
        vrows.sort(key=lambda r: float(r["t_sec"]))
        fps = float(vrows[0]["fps"])
        start_f, end_f = int(vrows[0]["fall_start"]), int(vrows[0]["fall_end"])
        has_fall = end_f > 0
        start_t, end_t = (start_f - 1) / fps, (end_f - 1) / fps

        smoother = VoteSmoother()
        alarms = [float(r["t_sec"]) for r in vrows
                  if smoother.update(float(r["t_sec"]), r["prob"])]

        if has_fall:
            hits = [t for t in alarms if start_t <= t <= end_t + DETECT_MARGIN_SEC]
            if hits:
                detected += 1
                latencies.append(hits[0] - start_t)
            else:
                missed.append(f"{key[0]}/{key[1]}")
            if any(t < start_t for t in alarms):
                prefall_fa += 1
        elif alarms:
            fa_videos += 1

    n_fall = detected + len(missed)
    n_nofall = len(by_video) - n_fall
    print(f"\n[EVENT] Falls detected: {detected}/{n_fall} "
          f"({detected / max(n_fall, 1):.1%})")
    if latencies:
        print(f"[EVENT] Alarm latency from fall start: "
              f"median={np.median(latencies):.2f}s max={max(latencies):.2f}s")
    print(f"[EVENT] No-fall videos with a false alarm: {fa_videos}/{n_nofall}")
    print(f"[EVENT] Fall videos with an alarm BEFORE the fall: {prefall_fa}/{n_fall}")
    if missed:
        print(f"[EVENT] Missed falls: {', '.join(sorted(missed))}")


def main():
    rows, X, y = load_dataset()
    groups = np.array([f"{r['scene']}/{r['video']}" for r in rows])

    print(f"\n[INFO] {N_FOLDS}-fold cross-validation grouped by video "
          f"(no video in both train and test)...")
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
    print("\nClassification report (out-of-fold, frame level):")
    print(classification_report(y, pred, target_names=["no_fall", "fall"]))
    print("Confusion matrix:")
    print(confusion_matrix(y, pred))

    event_metrics(rows, oof_prob)

    print("\n[INFO] Training final model on all data...")
    final = make_model().fit(X, y)
    for name, imp in sorted(zip(FEATURE_NAMES, final.feature_importances_),
                            key=lambda x: -x[1]):
        print(f"  importance {name:16s} {imp:.3f}")

    bundle = {
        "type": "frame",
        "model": final,
        "feature_names": FEATURE_NAMES,
        "smoothing": DEFAULT_SMOOTHING,
        "n_videos": len(set(groups)),
        "n_rows": len(rows),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n[OK] Saved model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
