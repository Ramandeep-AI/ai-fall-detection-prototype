"""Unit tests for the dataset-independent core logic.

Everything here runs without the Le2i dataset, a webcam, or trained models:
labeling policy, annotation parsing, temporal feature tracking, alarm
smoothing, and window statistics.
"""
import numpy as np
import pytest

from src.features import (SEQ_MIN_SAMPLES, TemporalTracker, VoteSmoother,
                          WindowFeaturizer, compute_window_features,
                          FEATURE_NAMES, STATIC_FEATURES,
                          WINDOW_FEATURE_NAMES)
from src.le2i import (MANUAL_START_BUFFER_SEC, POST_FALL_KEEP_SEC, VideoEntry,
                      parse_annotation)


# ---------------- labeling policy ----------------
def entry(start, end, manual=False):
    return VideoEntry("Test", "video (1).avi", None, start, end, manual=manual)


def test_no_fall_video_is_all_negative():
    e = entry(0, 0)
    assert e.label_for_frame(0, 25.0) == 0
    assert e.label_for_frame(500, 25.0) == 0


def test_fall_window_labeling():
    e = entry(100, 120, manual=False)  # 1-based annotation frames
    assert e.label_for_frame(50, 25.0) == 0          # pre-fall
    assert e.label_for_frame(99, 25.0) == 1          # frame 100, fall start
    assert e.label_for_frame(119, 25.0) == 1         # during fall
    # within POST_FALL_KEEP_SEC after the fall end: still positive
    assert e.label_for_frame(119 + int(1.9 * 25), 25.0) == 1
    # far beyond: excluded, not negative
    assert e.label_for_frame(119 + int(3.0 * 25), 25.0) is None


def test_manual_window_excludes_uncertain_boundary():
    e = entry(100, 120, manual=True)
    buffer_frames = int(MANUAL_START_BUFFER_SEC * 25.0)
    # inside the pre-start buffer: excluded (hand annotation is +/- 4 frames)
    assert e.label_for_frame(99 - 1, 25.0) is None
    assert e.label_for_frame(99 - buffer_frames, 25.0) is None
    # before the buffer: clean negative
    assert e.label_for_frame(99 - buffer_frames - 1, 25.0) == 0


# ---------------- annotation parsing ----------------
def test_parse_annotation_standard_layout(tmp_path):
    p = tmp_path / "video (1).txt"
    p.write_text("48\n80\n1,1,0,0,0,0\n2,1,0,0,0,0\n")
    assert parse_annotation(p) == (48, 80)


def test_parse_annotation_recovers_buried_window(tmp_path):
    # Coffee_room_02/video (50).txt has the window mid-file between bbox rows
    p = tmp_path / "video (50).txt"
    p.write_text("1,1,249,152,318,240\n2,1,249,152,318,240\n"
                 "1816\n1852\n3,8,148,153,269,238\n")
    assert parse_annotation(p) == (1816, 1852)


def test_parse_annotation_orders_reversed_window(tmp_path):
    p = tmp_path / "video (2).txt"
    p.write_text("80\n48\n")
    assert parse_annotation(p) == (48, 80)


def test_parse_annotation_rejects_empty_file(tmp_path):
    p = tmp_path / "video (3).txt"
    p.write_text("")
    with pytest.raises(ValueError):
        parse_annotation(p)


# ---------------- temporal tracker ----------------
def static_row(hip_y):
    row = [0.0] * len(STATIC_FEATURES)
    row[STATIC_FEATURES.index("hip_y_norm")] = hip_y
    return row


def test_tracker_warms_up_then_emits_velocities():
    tr = TemporalTracker(horizon_sec=0.4, min_history_sec=0.25)
    assert tr.update(0.0, static_row(0.5)) is None  # no history yet
    out = tr.update(0.3, static_row(0.8))           # 0.3s later, hip fell 0.3
    assert out is not None
    assert len(out) == len(FEATURE_NAMES)
    hip_vel = out[FEATURE_NAMES.index("hip_y_vel")]
    assert hip_vel == pytest.approx(0.3 / 0.3, rel=1e-6)


def test_tracker_reset_restarts_warmup():
    tr = TemporalTracker()
    tr.update(0.0, static_row(0.5))
    tr.update(0.3, static_row(0.5))
    tr.reset()
    assert tr.update(10.0, static_row(0.5)) is None


# ---------------- vote smoother ----------------
def test_smoother_requires_min_votes_and_ratio():
    sm = VoteSmoother({"prob_threshold": 0.5, "window_sec": 0.8,
                       "vote_ratio": 0.6, "min_votes": 4})
    t = 0.0
    # three high votes: below min_votes, no alarm yet
    for _ in range(3):
        assert sm.update(t, 0.9) is False
        t += 0.1
    # fourth high vote: 4/4 above threshold -> alarm
    assert sm.update(t, 0.9) is True


def test_smoother_forgets_votes_outside_window():
    sm = VoteSmoother({"prob_threshold": 0.5, "window_sec": 0.8,
                       "vote_ratio": 0.6, "min_votes": 4})
    for i in range(4):
        sm.update(i * 0.1, 0.9)
    # 10 seconds later, old votes have expired; a single low vote cannot alarm
    assert sm.update(10.0, 0.2) is False


# ---------------- window features ----------------
def test_window_features_shape_and_stats():
    rows = [[float(i)] * len(FEATURE_NAMES) for i in range(5)]
    out = compute_window_features(rows)
    assert len(out) == len(WINDOW_FEATURE_NAMES)
    i_mean = WINDOW_FEATURE_NAMES.index(f"{FEATURE_NAMES[0]}_mean")
    i_min = WINDOW_FEATURE_NAMES.index(f"{FEATURE_NAMES[0]}_min")
    i_max = WINDOW_FEATURE_NAMES.index(f"{FEATURE_NAMES[0]}_max")
    i_delta = WINDOW_FEATURE_NAMES.index(f"{STATIC_FEATURES[0]}_delta")
    assert out[i_mean] == pytest.approx(2.0)
    assert out[i_min] == 0.0
    assert out[i_max] == 4.0
    assert out[i_delta] == pytest.approx(4.0)


def test_window_featurizer_warms_up():
    fz = WindowFeaturizer()
    t = 0.0
    emitted = None
    for i in range(SEQ_MIN_SAMPLES + 2):
        emitted = fz.update(t, [0.0] * len(FEATURE_NAMES))
        t += 0.15
    assert emitted is not None
    assert len(emitted) == len(WINDOW_FEATURE_NAMES)
