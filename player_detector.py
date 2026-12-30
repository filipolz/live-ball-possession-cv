"""
Finds players, goalkeepers and referees in a frame.

It uses our own trained YOLO model (models/player_detector.pt).

After detection, two clean-up rules are applied:
  -Anyone whose feet are not on the pitch is dropped (fans, stewards,
    camera operators).
  -Referees standing right at the edge of the pitch are dropped, because
    those are the linesmen.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from ball_detector import default_device
from pitch import distance_to_pitch_edge, pitch_mask

CLASS_NAMES = ["player", "goalkeeper", "referee"]
TRAINED_MODEL = Path(__file__).parent / "models" / "player_detector.pt"
FALLBACK_MODEL = "yolo11s.pt"
COCO_PERSON = 0


@dataclass
class Detection:
    box: np.ndarray  # x1, y1, x2, y2
    cls: str
    conf: float
    team: int | None = None  # 0 or 1, filled in by team_classifier.py; None for referees

    @property
    def feet(self):
        x1, _, x2, y2 = self.box
        return int((x1 + x2) / 2), int(y2)


class PlayerDetector:
    def __init__(
        self,
        model_path=None,
        conf=0.25,
        imgsz=1280,
        off_pitch_tolerance=10,
        linesman_edge_ratio=0.04,
        device=None,
    ):
        if model_path is None:
            model_path = TRAINED_MODEL if TRAINED_MODEL.exists() else FALLBACK_MODEL
        self.model = YOLO(str(model_path))
        self.is_trained = Path(str(model_path)).resolve() == TRAINED_MODEL.resolve()
        self.conf = conf
        self.imgsz = imgsz
        # Feet can be this many pixels off the pitch and still count as on it.
        self.off_pitch_tolerance = off_pitch_tolerance
        # Referees closer than this fraction of frame height to the pitch edge are linesmen.
        self.linesman_edge_ratio = linesman_edge_ratio
        self.device = device or default_device()

    def raw_detect(self, frame):
        classes = None if self.is_trained else [COCO_PERSON]
        result = self.model(
            frame, conf=self.conf, imgsz=self.imgsz, classes=classes, verbose=False,
            device=self.device,
        )[0]
        detections = []
        for box, cls_id, conf in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.cls.cpu().numpy().astype(int),
            result.boxes.conf.cpu().numpy(),
        ):
            name = CLASS_NAMES[cls_id] if self.is_trained else "player"
            detections.append(Detection(box, name, float(conf)))
        return detections

    def detect(self, frame, mask=None, drop_linesmen=True):
        if mask is None:
            mask = pitch_mask(frame)
        edge_dist = distance_to_pitch_edge(mask)
        h, w = mask.shape
        linesman_dist = self.linesman_edge_ratio * h

        kept = []
        for det in self.raw_detect(frame):
            fx, fy = det.feet
            fx, fy = min(max(fx, 0), w - 1), min(max(fy, 0), h - 1)

            if not self._on_pitch(mask, fx, fy):
                continue
            if drop_linesmen and det.cls == "referee" and edge_dist[fy, fx] < linesman_dist:
                continue
            kept.append(det)
        return kept

    def _on_pitch(self, mask, fx, fy):
        t = self.off_pitch_tolerance
        h, w = mask.shape
        patch = mask[max(fy - t, 0):min(fy + t + 1, h), max(fx - t, 0):min(fx + t + 1, w)]
        return bool(patch.any())
