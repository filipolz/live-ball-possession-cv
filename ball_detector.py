"""
Finds the ball in a frame.

It uses our own one-class YOLO model (models/ball_detector.pt), trained on
640x640 crops at the video's native resolution so the tiny ball is never
shrunk. Two ways to search:
  -detect_window looks in one 640x640 crop around where the ball should be.
    This is fast and is what the tracker uses while it is following the ball.
  -detect_full searches the whole frame, to find the ball again after it has
    been lost. Frames up to 1280 px wide (our 720p footage) go through in one
    pass at full size; bigger frames are cut into overlapping 640x640 tiles.

Every candidate then has to pass three checks:
  -Its size must make sense next to the players (not a head, not a speck).
  -It must be on the pitch, or above it, because a ball in the air can sit
    over the stands in the image.
  -It must not sit on the top part of a player box, where heads are.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

CLASS_NAMES = ["ball"]
TRAINED_MODEL = Path(__file__).parent / "models" / "ball_detector.pt"
COCO_MODEL = "yolo11x.pt"
COCO_SPORTS_BALL = 32
TILE = 640


@dataclass
class BallCandidate:
    center: tuple  # x, y
    box: np.ndarray  # x1, y1, x2, y2
    conf: float


def tile_origins(length, tile, overlap):
    """Start positions of tiles that cover 0..length with at least `overlap` shared pixels."""
    if length <= tile:
        return [0]
    n = int(np.ceil((length - overlap) / (tile - overlap)))
    return [int(round(i * (length - tile) / (n - 1))) for i in range(n)]


def nms(candidates, iou_threshold=0.3):
    kept = []
    for cand in sorted(candidates, key=lambda c: -c.conf):
        if all(box_iou(cand.box, k.box) < iou_threshold for k in kept):
            kept.append(cand)
    return kept


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class BallDetector:
    def __init__(
        self,
        model_path=None,
        conf=0.15,
        tile_overlap=96,
        single_pass_size=1280,
        min_size_ratio=0.04,
        max_size_ratio=0.6,
        above_pitch_ratio=0.25,
        pitch_side_tolerance=20,
        head_ratio=0.2,
        device=None,
    ):
        if model_path is None:
            if not TRAINED_MODEL.exists():
                raise FileNotFoundError(
                    f"{TRAINED_MODEL} not found. Train it with: python -m tools.train_ball_detector"
                )
            model_path = TRAINED_MODEL
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.tile_overlap = tile_overlap
        self.single_pass_size = single_pass_size
        # Ball width must be between these fractions of the median player height.
        self.min_size_ratio = min_size_ratio
        self.max_size_ratio = max_size_ratio
        # A ball can be this fraction of the frame height above the pitch (in the air).
        self.above_pitch_ratio = above_pitch_ratio
        self.pitch_side_tolerance = pitch_side_tolerance
        # Candidates in the top fraction of a player box are treated as heads.
        self.head_ratio = head_ratio
        self.device = device or default_device()

    def _run(self, crops, imgsz=TILE):
        results = self.model(
            crops, conf=self.conf, imgsz=imgsz, verbose=False, device=self.device
        )
        out = []
        for result in results:
            out.append([
                (box, float(conf))
                for box, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy())
            ])
        return out

    def _detect_at(self, frame, origins, size=TILE):
        h, w = frame.shape[:2]
        crops = [frame[y:min(y + size, h), x:min(x + size, w)] for x, y in origins]
        candidates = []
        for (ox, oy), boxes in zip(origins, self._run(crops, size)):
            for box, conf in boxes:
                box = box + np.array([ox, oy, ox, oy], dtype=np.float32)
                center = (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))
                candidates.append(BallCandidate(center, box, conf))
        return nms(candidates)

    def detect_window(self, frame, center, players=None, mask=None):
        h, w = frame.shape[:2]
        x = int(np.clip(center[0] - TILE / 2, 0, max(w - TILE, 0)))
        y = int(np.clip(center[1] - TILE / 2, 0, max(h - TILE, 0)))
        return self.filter(self._detect_at(frame, [(x, y)]), frame, players, mask)

    def detect_full(self, frame, players=None, mask=None):
        h, w = frame.shape[:2]
        if max(h, w) <= self.single_pass_size:
            # The whole frame fits in one pass without shrinking: same scale as the tiles, faster.
            size = int(np.ceil(max(h, w) / 32) * 32)
            return self.filter(self._detect_at(frame, [(0, 0)], size), frame, players, mask)
        origins = [
            (x, y)
            for y in tile_origins(h, TILE, self.tile_overlap)
            for x in tile_origins(w, TILE, self.tile_overlap)
        ]
        return self.filter(self._detect_at(frame, origins), frame, players, mask)

    def filter(self, candidates, frame, players=None, mask=None):
        players = players or []
        heights = [d.box[3] - d.box[1] for d in players]
        player_h = float(np.median(heights)) if heights else None
        return [
            c for c in candidates
            if self._size_ok(c, player_h)
            and (mask is None or self._pitch_ok(c, mask))
            and not self._on_head(c, players)
        ]

    def _size_ok(self, cand, player_h):
        if player_h is None:
            return True
        size = max(cand.box[2] - cand.box[0], cand.box[3] - cand.box[1])
        return self.min_size_ratio * player_h <= size <= self.max_size_ratio * player_h

    def _pitch_ok(self, cand, mask):
        h, w = mask.shape
        x, y = int(np.clip(cand.center[0], 0, w - 1)), int(np.clip(cand.center[1], 0, h - 1))
        t = self.pitch_side_tolerance
        below = int(self.above_pitch_ratio * h)
        patch = mask[max(y - t, 0):min(y + below + 1, h), max(x - t, 0):min(x + t + 1, w)]
        return bool(patch.any())

    def _on_head(self, cand, players):
        cx, cy = cand.center
        for det in players:
            x1, y1, x2, y2 = det.box
            if x1 <= cx <= x2 and y1 <= cy <= y1 + self.head_ratio * (y2 - y1):
                return True
        return False


class CocoBallDetector(BallDetector):
    """Stock COCO "sports ball" detector, only used to pre-draw labels before our model exists."""

    def __init__(self, conf=0.05, **kwargs):
        super().__init__(COCO_MODEL, conf=conf, **kwargs)

    def detect_full(self, frame, players=None, mask=None):
        result = self.model(
            frame, conf=self.conf, imgsz=1280, classes=[COCO_SPORTS_BALL],
            verbose=False, device=self.device,
        )[0]
        candidates = []
        for box, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            center = (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))
            candidates.append(BallCandidate(center, box, float(conf)))
        candidates.sort(key=lambda c: -c.conf)
        return self.filter(candidates, frame, players, mask)


def default_device():
    return "mps" if torch.backends.mps.is_available() else None
