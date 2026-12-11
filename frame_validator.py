"""
Decides whether a single video frame is a wide-angle shot of the pitch that is
worth processing for possession tracking.

A frame is valid when all of these are true:
  1. The camera classifier says it comes from the main wide camera (not a
     replay, close-up or other angle). Skipped until that model is trained.
  2. Enough of the frame is grass (green pixels in HSV color space).
  3. The players look small - several people are found on the pitch and
     their boxes are tiny compared to the whole frame.

The cheap checks run first, so the slower ones only run when needed.
"""

import numpy as np

from camera_classifier import CameraClassifier
from pitch import grass_mask, pitch_mask
from player_detector import PlayerDetector


class FrameValidator:
    def __init__(
        self,
        grass_hue_range=(30, 80),
        grass_sat_min=40,
        grass_val_min=40,
        min_grass_ratio=0.45,
        max_player_box_ratio=0.005,
        min_players_detected=3,
        use_camera_classifier=True,
        detector=None,
    ):
        self.grass_hue_range = grass_hue_range
        self.grass_sat_min = grass_sat_min
        self.grass_val_min = grass_val_min
        self.min_grass_ratio = min_grass_ratio
        self.max_player_box_ratio = max_player_box_ratio
        self.min_players_detected = min_players_detected
        self.detector = detector or PlayerDetector()
        self.camera = (
            CameraClassifier() if use_camera_classifier and CameraClassifier.available() else None
        )

    def grass_mask(self, frame):
        return grass_mask(frame, self.grass_hue_range, self.grass_sat_min, self.grass_val_min)

    def check_camera(self, frame):
        if self.camera is None:
            return True, None
        return self.camera.is_main(frame)

    def check_grass(self, frame, mask=None):
        if mask is None:
            mask = self.grass_mask(frame)
        ratio = np.count_nonzero(mask) / mask.size
        return ratio >= self.min_grass_ratio, ratio

    def check_player_size(self, frame, grass=None):
        frame_area = frame.shape[0] * frame.shape[1]
        detections = self.detector.detect(frame, pitch_mask(frame, grass))
        boxes = np.array([d.box for d in detections]).reshape(-1, 4)

        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        median_ratio = float(np.median(areas / frame_area)) if len(areas) else 0.0

        passed = (
            len(detections) >= self.min_players_detected
            and median_ratio <= self.max_player_box_ratio
        )
        stats = {
            "num_players": len(detections),
            "median_box_ratio": median_ratio,
            "detections": detections,
        }
        return passed, stats

    def is_valid(self, frame):
        info = {
            "camera_ok": False, "main_camera_prob": None,
            "grass_ok": False, "grass_ratio": 0.0,
            "players_ok": False, "num_players": 0, "median_box_ratio": 0.0, "detections": [],
        }

        info["camera_ok"], info["main_camera_prob"] = self.check_camera(frame)
        if not info["camera_ok"]:
            return False, info

        grass = self.grass_mask(frame)
        info["grass_ok"], info["grass_ratio"] = self.check_grass(frame, grass)
        if not info["grass_ok"]:
            return False, info

        players_ok, stats = self.check_player_size(frame, grass)
        info.update(players_ok=players_ok, **stats)
        return players_ok, info
