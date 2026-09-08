"""SHAP analysis of the shipped window ("down") model.

Explains what the RandomForest actually uses to decide "fall", globally and
on three telling cases:

  1. a confidently detected real fall,
  2. the Office video (11) deliberate lie-down (hard negative: the person
     ends up on the floor without falling),
  3. the weakest-scored real fall (the pose-dropout failure mode).

Uses shap.TreeExplainer, which computes exact Shapley values for tree
ensembles. The explanation is computed on the training windows, so it
describes what the shipped model relies on, not held-out performance.

Run:  python -m src.explain_shap
Outputs land in outputs/shap/.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from .train_window_model import build_window_dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT_DIR / "models" / "fall_detector_window.pkl"
OUT_DIR = ROOT_DIR / "outputs" / "shap"

GLOBAL_SAMPLE = 4000  # rows used for the global beeswarm/bar plots
RNG = np.random.default_rng(42)


def positive_class_explanation(explainer, X, feature_names):
    """SHAP Explanation restricted to the 'fall' class."""
    ex = explainer(X, check_additivity=False)
    if ex.values.ndim == 3:  # (rows, features, classes)
        idx = 1
        ex = shap.Explanation(
            values=ex.values[:, :, idx],
            base_values=ex.base_values[:, idx],
            data=ex.data,
            feature_names=feature_names,
        )
    return ex


def save(fig_path):
    plt.gcf().set_size_inches(9, 6)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] wrote {fig_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_FILE)
    model, feature_names = bundle["model"], bundle["feature_names"]
    rows, X, y = build_window_dataset(bundle["label_policy"])
    prob = model.predict_proba(X)[:, list(model.classes_).index(1)]

    explainer = shap.TreeExplainer(model)

    # ---- global picture on a stratified sample --------------------------
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    take_pos = RNG.choice(pos, min(len(pos), GLOBAL_SAMPLE // 2), replace=False)
    take_neg = RNG.choice(neg, min(len(neg), GLOBAL_SAMPLE // 2), replace=False)
    sample = np.concatenate([take_pos, take_neg])

    ex = positive_class_explanation(explainer, X[sample], feature_names)

    shap.plots.beeswarm(ex, max_display=14, show=False)
    save(OUT_DIR / "global_beeswarm.png")

    shap.plots.bar(ex, max_display=14, show=False)
    save(OUT_DIR / "global_bar.png")

    mean_abs = np.abs(ex.values).mean(axis=0)
    order = np.argsort(-mean_abs)
    print("\nTop 10 features by mean |SHAP| (fall class):")
    for i in order[:10]:
        print(f"  {feature_names[i]:28s} {mean_abs[i]:.4f}")

    # ---- three local cases ----------------------------------------------
    def video_of(i):
        r = rows[i]
        return f"{r['scene']}/{r['video']} frame {r['frame_idx']}"

    # 1. the fall the model is most sure about
    best_fall = pos[np.argmax(prob[pos])]
    # 2. the deliberate lie-down: highest-scoring window of Office video (11)
    office11 = [i for i, r in enumerate(rows)
                if r["scene"] == "Office" and r["video"] == "video (11).avi"]
    liedown = office11[int(np.argmax(prob[office11]))]
    # 3. the real fall the model scores lowest (pose dropout)
    worst_fall = pos[np.argmin(prob[pos])]

    cases = [
        ("case_true_fall.png", best_fall, "confident true fall"),
        ("case_liedown.png", liedown, "deliberate lie-down (Office 11)"),
        ("case_missed_fall.png", worst_fall, "weakest-scored real fall"),
    ]
    for fname, i, label in cases:
        exi = positive_class_explanation(explainer, X[i:i + 1], feature_names)
        shap.plots.waterfall(exi[0], max_display=12, show=False)
        save(OUT_DIR / fname)
        print(f"  {label}: {video_of(i)}, p(fall)={prob[i]:.3f}")


if __name__ == "__main__":
    main()
