# Real-Time Fall Detection

Real-time fall detection prototype built with OpenCV, MediaPipe Pose, and
Random Forest classification. Runs entirely on CPU and demonstrates an
interpretable, privacy-aware pipeline for assistive safety monitoring.

This is a research prototype and **not a medical device**.

![System architecture](outputs/screenshots/system_architecture.png)

---

## Overview

The system explores whether interpretable biomechanical features derived from
pose estimation can support real-time fall detection in a lightweight
pipeline:

1. **Pose estimation** — MediaPipe Pose (33 landmarks per frame, CPU-only)
2. **Feature extraction** — 6 postural features plus 3 time-based velocity
   features, computed identically in training and inference from a single
   shared module
3. **Classification** — Random Forest over per-frame features or over
   1.5-second window statistics (sequence models)
4. **Temporal smoothing** — a time-windowed vote turns per-frame
   probabilities into a stable alarm with a 5-second latch

Design goals: CPU-only real-time operation, interpretable feature logic,
reduced identity exposure (pose landmarks rather than raw video), and
predictable, explainable behaviour.

---

## Dataset

Training uses the public [Le2i fall detection dataset](https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia)
(Charfi et al., 2013), which is **not included in this repository**. To
reproduce feature extraction, download the dataset and point the pipeline at
it:

```bash
export LE2I_DIR="/path/to/le2i/archive"
python -m src.preprocess
```

Pre-extracted features (`data/processed/features.csv`) and trained models
(`models/`) are included, so training, evaluation, and the live demo run
without the dataset.

**186 of the 190 videos are used** (126 fall / 60 no-fall) across four
scenes: Coffee room, Home, Lecture room, and Office. Labels come from the
per-frame fall windows in the Le2i annotation files where available (130
videos, including one file with a malformed layout that is handled
explicitly). The Lecture room and Office scenes ship without annotations, so
all 59 of their videos were reviewed frame by frame: 29 falls received
manually annotated fall windows and the remainder were verified fall-free.
Exclusions: 3 byte-identical duplicates and 1 ambiguous video.

Only the fall itself (plus 2 s of lying afterwards) is labeled positive;
pre-fall activity is negative and ambiguous late post-fall frames are
excluded. Le2i format is 320x240 @ 25 fps, with the Home scenes at 24 fps
and some clips at 320x180 — all temporal logic is defined in seconds, so
mixed frame rates and a variable-rate webcam are handled uniformly.

---

## Models and results

Evaluation uses 5-fold cross-validation **grouped by video** — no video
contributes frames to both training and test folds — with event-level
metrics that simulate the realtime alarm on held-out videos.

| Model | Positive class | Falls detected | Median latency | No-fall videos with false alarm |
|---|---|---|---|---|
| `frame` | fall + lying | 120/126 (95.2%) | 0.51 s | 4/60 |
| `window` (default) | fall + lying | **121/126 (96.0%)** | 0.58 s | 7/60 |
| `motion` | fall movement only | 113/126 (89.7%) | 0.58 s | **3/60** |

- The `frame` and `window` models treat lying on the floor immediately after
  a fall as positive — maximum sensitivity, but a deliberate lie-down also
  raises the alarm.
- The `motion` model is trained on the fall movement only, so it
  distinguishes falling from deliberately lying down (verified on a held-out
  slow lie-down video: no alarm, peak probability 0.17), at the cost of
  missing falls whose motion the pose estimator never observed.
- Remaining misses across all models trace to pose-estimation dropout during
  the fall: occlusion behind furniture, motion blur, and low-resolution
  clips.

Frame-level out-of-fold metrics: `frame` 0.974 accuracy / 0.91 fall F1;
`window` 0.979 / 0.93; `motion` 0.986 accuracy / 0.87 fall recall.

---

## Repository structure

```
src/
  le2i.py                dataset inventory, annotation parsing, labeling policy
  features.py            shared feature extraction, temporal tracking, smoothing
  preprocess.py          dataset -> data/processed/features.csv
  train_model.py         per-frame model: grouped CV + event metrics
  train_window_model.py  sequence models ("down" and "motion" label policies)
  explain_shap.py        SHAP feature attribution for the shipped window model
  run_realtime.py        webcam demo
data/processed/          extracted features (committed)
models/                  trained model bundles (committed)
outputs/screenshots/     architecture diagram
outputs/shap/            SHAP plots (global and three local cases)
```

---

## Getting started

```bash
python3.10 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

```bash
# verify dataset access (requires the Le2i dataset, see above)
python -m src.le2i

# regenerate features from the dataset (~10 min, optional)
python -m src.preprocess

# train and evaluate
python -m src.train_model
python -m src.train_window_model            # "down" policy
python -m src.train_window_model motion     # "motion" policy

# live webcam demo (no dataset required)
python -m src.run_realtime                  # or: frame | window | motion
```

---

## Cloud integration

**[▶ 55-second live demo](https://youtu.be/b-rTquYopj0)** — a real (controlled)
fall detected by this model, reported to the FallWatch
platform on AWS, alerted on the live dashboard, and acknowledged.

Detected falls can be reported to the
[FallWatch platform](https://github.com/Ramandeep-AI/fallwatch-platform)
(REST API + PostgreSQL + analytics dashboard, deployed on AWS). Reporting is
off by default and enabled with a single environment variable:

```bash
FALLWATCH_API_URL=http://<fallwatch-server>:8000 \
FALLWATCH_API_KEY=<key> \
python -m src.run_realtime
```

(`FALLWATCH_API_KEY` is required when the platform enforces write
authentication.)

When the alarm fires, event metadata (type, confidence, device, timestamp)
is POSTed from a background thread with retry logic — the video loop never
blocks on the network, and no video leaves the device.

---

## What the model relies on (SHAP)

`python -m src.explain_shap` runs `shap.TreeExplainer` (exact Shapley values
for tree ensembles) over the shipped `window` model and writes five plots to
`outputs/shap/`. The explanation is computed on the training windows, so it
describes what the model uses, not held-out accuracy.

Globally, the largest contributions come from how low the shoulders and hips
end up in the window, how flat the body silhouette becomes, and the peak
downward hip speed. In other words the model has learned a two-part rule:
the person ends up low, and got there fast. Position alone is not enough,
which the local cases show.

- `case_true_fall.png`: a confidently detected fall, every signal agreeing.
- `case_liedown.png`: the deliberate lie-down in Office video 11 scores
  p = 0.065. The position features push towards an alarm (the person is low
  in the frame), but near-zero downward hip speed and a torso that never
  swings through horizontal overrule them.
- `case_missed_fall.png`: the weakest-scored real fall. The pose stream the
  model saw contains almost no fall: the silhouette stayed tall and the
  shoulders never registered low. This is MediaPipe pose dropout during the
  fall itself, and it is the dominant failure mode listed under Limitations.
  Fixing it lives upstream of the classifier.

Caveats: the lie-down video is part of the training pool of the shipped
model (it was held out only for the behavioural test reported above), and
SHAP describes the model's dependence on features, not causation.

---

## Limitations

- Pose-estimation dropout during falls is the dominant failure mode; a fall
  detector is blind whenever the pose estimator is.
- Le2i contains staged falls by a small number of actors under fixed,
  elevated cameras; webcam viewpoints differ, so domain shift is expected.
- Not validated for clinical or healthcare deployment.

---

## Dataset citation

> I. Charfi, J. Mitéran, J. Dubois, M. Atri, R. Tourki, "Optimised
> spatio-temporal descriptors for real-time fall detection: comparison of
> SVM and Adaboost based classification", Journal of Electronic Imaging,
> 22(4), 2013.

## Author

Ramandeep Singh — Independent Computer Vision Engineer, MSc Advanced Computer
Science
