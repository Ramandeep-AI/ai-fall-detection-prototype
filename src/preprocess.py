"""Extract pose features from the Le2i dataset into features.csv.

Reads videos directly from the dataset location (read-only), labels frames
from the fall windows (see le2i.py for the policy), and writes one row per
usable sampled frame.
"""
import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp

from .features import FEATURE_NAMES, TemporalTracker, extract_static
from .le2i import build_index

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FEATURES_FILE = PROCESSED_DIR / "features.csv"

FRAME_SAMPLE_RATE = 2  # every 2nd frame (~12 fps effective)

mp_pose = mp.solutions.pose

META_COLUMNS = ["scene", "video", "frame_idx", "t_sec", "fps",
                "fall_start", "fall_end", "label"]


def process_video(entry, rows):
    cap = cv2.VideoCapture(str(entry.path))
    if not cap.isOpened():
        print(f"[WARN] Could not open {entry.path}")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    tracker = TemporalTracker()
    n_rows = 0
    frame_idx = 0
    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      enable_segmentation=False,
                      min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % FRAME_SAMPLE_RATE == 0:
                results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if results.pose_landmarks:
                    t = frame_idx / fps
                    feats = tracker.update(t, extract_static(results, frame.shape))
                    label = entry.label_for_frame(frame_idx, fps)
                    # feats is None during temporal warm-up; label None marks
                    # ambiguous frames excluded from training
                    if feats is not None and label is not None:
                        rows.append([entry.scene, entry.name, frame_idx,
                                     f"{t:.3f}", f"{fps:.3f}",
                                     entry.fall_start, entry.fall_end, label]
                                    + [f"{v:.6f}" for v in feats])
                        n_rows += 1
            frame_idx += 1
    cap.release()
    return n_rows


def main():
    index = build_index()
    print(f"[INFO] Extracting features from {len(index)} videos "
          f"({sum(e.has_fall for e in index)} fall / "
          f"{sum(not e.has_fall for e in index)} no-fall)")

    rows = []
    t0 = time.time()
    for i, entry in enumerate(index, 1):
        n = process_video(entry, rows)
        print(f"[{i:3d}/{len(index)}] {entry.scene}/{entry.name}: {n} rows "
              f"(elapsed {time.time() - t0:.0f}s)", flush=True)

    with open(FEATURES_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(META_COLUMNS + FEATURE_NAMES)
        writer.writerows(rows)

    n_fall = sum(1 for r in rows if r[7] == 1)
    print(f"\n[OK] Saved {len(rows)} rows ({n_fall} fall / {len(rows) - n_fall} "
          f"no_fall) from {len(index)} videos to {FEATURES_FILE}")


if __name__ == "__main__":
    main()
