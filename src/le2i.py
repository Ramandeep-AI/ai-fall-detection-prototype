"""Le2i dataset access: video inventory, annotation parsing, frame labeling.

The dataset directory is treated as read-only. Set the LE2I_DIR environment
variable to override the default location.

Labeling policy (per sampled frame):
  0 (no_fall)  - frames before the annotated fall start, and all frames of
                 videos verified to contain no fall.
  1 (fall)     - frames from the annotated fall start until POST_FALL_KEEP_SEC
                 after the fall end (the person is still on the ground).
  None         - later post-fall frames are excluded from training: the person
                 may still be lying down or may already be getting up, and no
                 ground truth exists for that transition.
"""
import os
from dataclasses import dataclass
from pathlib import Path

# Point LE2I_DIR at your local copy of the Le2i dataset; defaults to a
# repo-relative folder so no machine-specific path is baked in.
ARCHIVE_DIR = Path(os.environ.get("LE2I_DIR", "data/le2i"))

# scene name -> (videos dir, annotations dir or None)
# Folder names are inconsistent in the distribution ("Annotations_files",
# "Lecture room"); these paths match the actual layout.
SCENES = {
    "Coffee_room_01": ("Coffee_room_01/Coffee_room_01/Videos",
                       "Coffee_room_01/Coffee_room_01/Annotation_files"),
    "Coffee_room_02": ("Coffee_room_02/Coffee_room_02/Videos",
                       "Coffee_room_02/Coffee_room_02/Annotations_files"),
    "Home_01": ("Home_01/Home_01/Videos", "Home_01/Home_01/Annotation_files"),
    "Home_02": ("Home_02/Home_02/Videos", "Home_02/Home_02/Annotation_files"),
    "Lecture_room": ("Lecture_room/Lecture room", None),
    "Office": ("Office/Office", None),
}

# Byte-identical duplicate pairs present in the distribution (MD5-verified);
# the second file of each pair is skipped.
DUPLICATES = {
    ("Home_01", "video (3).avi"),
    ("Home_01", "video (21).avi"),
    ("Home_02", "video (50).avi"),
}

# Lecture_room and Office ship without annotation files, so every video in
# those scenes was reviewed manually frame by frame and classified.
VERIFIED_NO_FALL = (
    [("Lecture_room", f"video ({i}).avi") for i in range(15, 28)]
    + [("Office", f"video ({i}).avi") for i in range(18, 34)]
    + [("Office", "video (11).avi")]  # deliberate slow lie-down: hard negative
)

# Manually annotated fall windows (1-based frames, precision ~4 frames) for
# the Lecture_room and Office fall videos. A short buffer before each manual
# fall start is excluded from training (MANUAL_START_BUFFER_SEC) so estimation
# imprecision cannot contaminate the negative class.
MANUAL_FALL_WINDOWS = {
    ("Lecture_room", "video (1).avi"): (175, 190),
    ("Lecture_room", "video (2).avi"): (387, 403),
    ("Lecture_room", "video (3).avi"): (465, 490),
    ("Lecture_room", "video (4).avi"): (300, 315),
    ("Lecture_room", "video (5).avi"): (264, 280),
    ("Lecture_room", "video (6).avi"): (165, 185),
    ("Lecture_room", "video (7).avi"): (226, 240),
    ("Lecture_room", "video (8).avi"): (590, 615),
    ("Lecture_room", "video (9).avi"): (778, 795),
    ("Lecture_room", "video (10).avi"): (344, 362),
    ("Lecture_room", "video (11).avi"): (244, 280),
    ("Lecture_room", "video (12).avi"): (586, 606),
    ("Lecture_room", "video (13).avi"): (308, 332),
    ("Lecture_room", "video (14).avi"): (332, 358),
    ("Office", "video (1).avi"): (293, 315),
    ("Office", "video (2).avi"): (150, 178),
    ("Office", "video (3).avi"): (345, 372),
    ("Office", "video (4).avi"): (186, 210),
    ("Office", "video (5).avi"): (136, 155),
    ("Office", "video (6).avi"): (312, 332),
    ("Office", "video (7).avi"): (110, 130),
    ("Office", "video (8).avi"): (290, 317),
    ("Office", "video (9).avi"): (64, 95),
    ("Office", "video (10).avi"): (158, 184),
    ("Office", "video (13).avi"): (662, 700),
    ("Office", "video (14).avi"): (71, 95),
    ("Office", "video (15).avi"): (222, 248),
    ("Office", "video (16).avi"): (240, 280),
    ("Office", "video (17).avi"): (106, 130),
}

# Office video (12) contains an ambiguous kneel-then-roll movement that is
# neither a clean fall nor a clean negative; it is excluded entirely.
EXCLUDED_AMBIGUOUS = {("Office", "video (12).avi")}

POST_FALL_KEEP_SEC = 2.0        # seconds after fall end still labeled as fall
MANUAL_START_BUFFER_SEC = 0.5   # excluded zone before manual fall windows


@dataclass
class VideoEntry:
    scene: str
    name: str            # e.g. "video (49).avi"
    path: Path
    fall_start: int      # 1-based frame, 0 = no fall
    fall_end: int        # 1-based frame, 0 = no fall
    manual: bool = False # window annotated manually (vs Le2i annotation file)

    @property
    def has_fall(self) -> bool:
        return self.fall_end > 0

    def label_for_frame(self, frame_idx: int, fps: float):
        """Label a 0-based OpenCV frame index. Returns 1, 0 or None (excluded)."""
        if not self.has_fall:
            return 0
        f = frame_idx + 1  # annotations are 1-based
        start = self.fall_start
        if self.manual and start - int(MANUAL_START_BUFFER_SEC * fps) <= f < start:
            return None  # uncertain boundary of a manually annotated window
        if f < start:
            return 0
        if f <= self.fall_end + int(POST_FALL_KEEP_SEC * fps):
            return 1
        return None


def parse_annotation(path: Path):
    """Return (fall_start, fall_end) from a Le2i annotation file.

    The fall window normally occupies the first two lines, but at least one
    file (Coffee_room_02/video (50).txt) has it embedded between bounding box
    lines, so single-number lines are collected from anywhere in the file.
    """
    header = []
    for line in path.read_text(errors="replace").splitlines():
        parts = line.strip().split(",")
        if len(parts) == 1 and parts[0].strip().isdigit():
            header.append(int(parts[0]))
            if len(header) == 2:
                break
    if len(header) < 2:
        raise ValueError(f"No fall window found in {path}")
    start, end = header
    if end < start:
        start, end = end, start
    return start, end


def build_index():
    """Enumerate all usable videos with their fall windows."""
    if not ARCHIVE_DIR.exists():
        raise FileNotFoundError(
            f"Le2i dataset not found at {ARCHIVE_DIR}. Mount the drive or "
            f"set the LE2I_DIR environment variable to the dataset location.")

    entries = []
    verified = set(VERIFIED_NO_FALL)
    for scene, (videos_rel, ann_rel) in SCENES.items():
        videos_dir = ARCHIVE_DIR / videos_rel
        for vp in sorted(videos_dir.glob("*.avi")):
            if vp.name.startswith("._"):  # macOS AppleDouble sidecar files
                continue
            key = (scene, vp.name)
            if key in DUPLICATES or key in EXCLUDED_AMBIGUOUS:
                continue
            if ann_rel is not None:
                ann = ARCHIVE_DIR / ann_rel / (vp.stem + ".txt")
                start, end = parse_annotation(ann)
                entries.append(VideoEntry(scene, vp.name, vp, start, end))
            elif key in MANUAL_FALL_WINDOWS:
                start, end = MANUAL_FALL_WINDOWS[key]
                entries.append(VideoEntry(scene, vp.name, vp, start, end,
                                          manual=True))
            elif key in verified:
                entries.append(VideoEntry(scene, vp.name, vp, 0, 0))
    return entries


if __name__ == "__main__":
    index = build_index()
    falls = [e for e in index if e.has_fall]
    print(f"[INFO] Usable videos: {len(index)} "
          f"({len(falls)} with falls, {len(index) - len(falls)} without)")
    per_scene = {}
    for e in index:
        per_scene.setdefault(e.scene, [0, 0])[e.has_fall] += 1
    for scene, (nf, f) in sorted(per_scene.items()):
        print(f"  {scene:16s} fall={f:3d}  no_fall={nf:3d}")
    durations = [(e.fall_end - e.fall_start + 1) for e in falls]
    print(f"[INFO] Fall window length: min={min(durations)} max={max(durations)} "
          f"mean={sum(durations)/len(durations):.1f} frames")
