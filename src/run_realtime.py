"""Realtime fall detection from the webcam.

Usage:
    python -m src.run_realtime            # sequence model if present
    python -m src.run_realtime frame      # per-frame model
    python -m src.run_realtime window     # sequence model, "person down" labels
    python -m src.run_realtime motion     # sequence model, fall-motion labels
                                          # (stays quiet on deliberate lie-downs)

Feature extraction is imported from features.py - the exact code used in
training - and the vote smoothing runs over a time window, so behaviour does
not depend on the webcam frame rate. Once triggered, the alarm is held for
5 s. Press 'q' to quit.
"""
import logging
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from . import cloud
from .features import (TemporalTracker, VoteSmoother, WindowFeaturizer,
                       extract_static)

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS = {
    "frame": ROOT_DIR / "models" / "fall_detector_frame.pkl",
    "window": ROOT_DIR / "models" / "fall_detector_window.pkl",
    "motion": ROOT_DIR / "models" / "fall_detector_window_motion.pkl",
}

WINDOW_NAME = "AI Fall Detection - Realtime"
ALARM_HOLD_SEC = 5.0  # keep FALL DETECTED on screen after a trigger

mp_pose = mp.solutions.pose


def pick_model_path():
    choice = sys.argv[1] if len(sys.argv) > 1 else None
    if choice is not None:
        if choice not in MODELS:
            raise SystemExit(f"Unknown model '{choice}' "
                             f"(use one of: {', '.join(MODELS)})")
        return MODELS[choice]
    return MODELS["window"] if MODELS["window"].exists() else MODELS["frame"]


def main():
    # configure logging here rather than at import so library users of these
    # modules never get a surprise root-logger configuration
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if cloud.enabled():
        print(f"[INFO] Cloud reporting enabled -> {cloud.API_URL} "
              f"(device {cloud.DEVICE_ID})")

    model_path = pick_model_path()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. "
                                f"Run: python -m src.train_model")
    bundle = joblib.load(model_path)
    model = bundle["model"]
    model_type = bundle.get("type", "frame")
    fall_index = list(model.classes_).index(1)
    print(f"[INFO] Loaded '{model_type}' model trained on "
          f"{bundle['n_videos']} videos ({bundle['n_rows']} frames)")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions.")
    print("[INFO] Webcam opened. Press 'q' to quit.")

    tracker = TemporalTracker()
    featurizer = WindowFeaturizer() if model_type == "window" else None
    smoother = VoteSmoother(bundle["smoothing"])
    frame_times = deque(maxlen=30)
    alarm_until = 0.0  # latch: alarm stays on until this timestamp

    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      enable_segmentation=False,
                      min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame from webcam.")
                break
            now = time.monotonic()
            frame_times.append(now)

            frame = cv2.flip(frame, 1)  # mirror for natural feel
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            fall_prob = 0.0
            if results.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                feats = tracker.update(now, extract_static(results, frame.shape))
                if feats is not None and featurizer is not None:
                    feats = featurizer.update(now, feats)  # window statistics
                if feats is not None:  # None during warm-up
                    X = np.array(feats, dtype=np.float32).reshape(1, -1)
                    fall_prob = float(model.predict_proba(X)[0][fall_index])
                    if smoother.update(now, fall_prob):
                        if now >= alarm_until:  # new episode, not an extension
                            cloud.report_fall(fall_prob)
                        alarm_until = now + ALARM_HOLD_SEC
            else:
                tracker.reset()  # person left the frame; restart history
                if featurizer is not None:
                    featurizer.reset()

            fall_flag = now < alarm_until
            if fall_flag:
                status, color = "FALL DETECTED", (0, 0, 255)
            else:
                status, color = "NO FALL", (0, 255, 0)

            fps = 0.0
            if len(frame_times) > 1:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

            h, w, _ = frame.shape
            cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), thickness=-1)
            cv2.putText(frame, status, (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, color, 3, cv2.LINE_AA)
            cv2.putText(frame, f"FPS: {fps:.1f}", (w - 160, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        cv2.LINE_AA)
            cv2.putText(frame, f"Fall prob: {fall_prob:.2f}", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Quitting realtime detection.")
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
