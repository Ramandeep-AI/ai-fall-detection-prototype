"""Shared feature extraction used by both training and realtime inference.

Static features are computed from a single MediaPipe Pose frame; temporal
features are rates of change over a fixed time horizon (seconds, not frames),
so they are comparable between the 24/25 fps dataset videos and a
variable-rate webcam stream.
"""
from collections import deque

import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

STATIC_FEATURES = [
    "torso_angle_deg",
    "hip_y_norm",
    "shoulder_y_norm",
    "bbox_w_norm",
    "bbox_h_norm",
    "bbox_aspect",
]
TEMPORAL_FEATURES = [
    "hip_y_vel",        # 1/s   (normalized image heights per second)
    "torso_angle_vel",  # deg/s
    "bbox_h_vel",       # 1/s
]
FEATURE_NAMES = STATIC_FEATURES + TEMPORAL_FEATURES

# Temporal smoothing of the classifier output, defined in time so behaviour
# is independent of the incoming frame rate.
DEFAULT_SMOOTHING = {
    "prob_threshold": 0.5,   # a frame votes "fall" above this probability
    "window_sec": 0.8,       # voting window length
    "vote_ratio": 0.6,       # fraction of votes needed to raise the alarm
    "min_votes": 4,          # minimum samples in the window before alarming
}


def extract_static(results, image_shape):
    """Static pose features for one frame. bbox_aspect (height/width of the
    landmark bounding box in pixels) is resolution- and aspect-ratio-
    independent."""
    height, width = image_shape[0], image_shape[1]
    landmarks = results.pose_landmarks.landmark

    def point(idx):
        lm = landmarks[idx]
        return np.array([lm.x * width, lm.y * height], dtype=np.float32)

    mid_shoulder = (point(mp_pose.PoseLandmark.LEFT_SHOULDER)
                    + point(mp_pose.PoseLandmark.RIGHT_SHOULDER)) / 2.0
    mid_hip = (point(mp_pose.PoseLandmark.LEFT_HIP)
               + point(mp_pose.PoseLandmark.RIGHT_HIP)) / 2.0

    vec = mid_shoulder - mid_hip
    # abs() on both components is deliberate: it folds the angle into 0-90
    # degrees ("how horizontal is the torso"), direction-agnostic. Computed
    # in pixel space (not normalized coords) so it is aspect-ratio-aware.
    torso_angle_deg = float(np.degrees(np.arctan2(abs(vec[0]), abs(vec[1]) + 1e-6)))

    xs = np.array([lm.x for lm in landmarks], dtype=np.float32) * width
    ys = np.array([lm.y for lm in landmarks], dtype=np.float32) * height
    bbox_w_px = float(xs.max() - xs.min())
    bbox_h_px = float(ys.max() - ys.min())

    return [
        torso_angle_deg,
        float(mid_hip[1] / height),
        float(mid_shoulder[1] / height),
        bbox_w_px / width,
        bbox_h_px / height,
        min(bbox_h_px / (bbox_w_px + 1e-6), 10.0),
    ]


class TemporalTracker:
    """Turns a stream of (t_seconds, static_features) into full feature rows.

    Velocities are measured against the oldest sample within `horizon_sec`.
    Until `min_history_sec` of history exists, update() returns None
    (warm-up) and callers must skip the frame.
    """

    def __init__(self, horizon_sec=0.4, min_history_sec=0.25):
        self.horizon_sec = horizon_sec
        self.min_history_sec = min_history_sec
        self._buf = deque()

    def reset(self):
        self._buf.clear()

    def update(self, t, static):
        self._buf.append((t, static))
        while self._buf and t - self._buf[0][0] > self.horizon_sec:
            self._buf.popleft()

        t_old, old = self._buf[0]
        dt = t - t_old
        if dt < self.min_history_sec:
            return None

        i_angle = STATIC_FEATURES.index("torso_angle_deg")
        i_hip = STATIC_FEATURES.index("hip_y_norm")
        i_bh = STATIC_FEATURES.index("bbox_h_norm")
        return static + [
            (static[i_hip] - old[i_hip]) / dt,
            (static[i_angle] - old[i_angle]) / dt,
            (static[i_bh] - old[i_bh]) / dt,
        ]


class VoteSmoother:
    """Time-windowed vote over per-frame fall probabilities."""

    def __init__(self, config=DEFAULT_SMOOTHING):
        self.cfg = config
        self._votes = deque()  # (t, bool)

    def update(self, t, fall_prob):
        self._votes.append((t, fall_prob > self.cfg["prob_threshold"]))
        while self._votes and t - self._votes[0][0] > self.cfg["window_sec"]:
            self._votes.popleft()
        if len(self._votes) < self.cfg["min_votes"]:
            return False
        ratio = sum(v for _, v in self._votes) / len(self._votes)
        return ratio >= self.cfg["vote_ratio"]


# --------------------------------------------------------------------------
# Sequence-model features: statistics of the base features over the last
# SEQ_WINDOW_SEC of history. A fall produces a large min-to-max swing and
# high variance within the window; a slow deliberate lie-down does not.
# --------------------------------------------------------------------------
SEQ_WINDOW_SEC = 1.5      # history length
SEQ_MIN_SAMPLES = 8       # minimum samples in the window before emitting
SEQ_MIN_SPAN_SEC = 1.0    # minimum time span covered by those samples

WINDOW_FEATURE_NAMES = (
    [f"{n}_{s}" for n in FEATURE_NAMES for s in ("mean", "std", "min", "max")]
    + [f"{n}_delta" for n in STATIC_FEATURES]
)


def compute_window_features(feature_rows):
    """feature_rows: array-like (n_samples, 9) ordered by time, covering the
    current window. Returns the flat window feature vector."""
    a = np.asarray(feature_rows, dtype=np.float32)
    stats = np.stack([a.mean(0), a.std(0), a.min(0), a.max(0)], axis=1).ravel()
    n_static = len(STATIC_FEATURES)
    delta = a[-1, :n_static] - a[0, :n_static]
    return np.concatenate([stats, delta])


class WindowFeaturizer:
    """Streams (t, base_features[9]) -> window feature vectors, or None while
    history is insufficient."""

    def __init__(self):
        self._buf = deque()  # (t, features)

    def reset(self):
        self._buf.clear()

    def update(self, t, base_features):
        self._buf.append((t, base_features))
        while self._buf and t - self._buf[0][0] > SEQ_WINDOW_SEC:
            self._buf.popleft()
        if (len(self._buf) < SEQ_MIN_SAMPLES
                or t - self._buf[0][0] < SEQ_MIN_SPAN_SEC):
            return None
        return compute_window_features([f for _, f in self._buf])
