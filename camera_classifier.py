"""
Tells whether a frame comes from the main wide broadcast camera or from
something else (replay, close-up, behind-the-goal angle, crowd, graphics).

It uses a small image classifier we train ourselves with
tools/train_camera_classifier.py, saved at models/camera_classifier.pt.
"""

from pathlib import Path

from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "models" / "camera_classifier.pt"
MAIN_CLASS = "main"


class CameraClassifier:
    def __init__(self, model_path=MODEL_PATH, min_confidence=0.5):
        self.model = YOLO(str(model_path))
        self.min_confidence = min_confidence
        self.main_index = next(i for i, n in self.model.names.items() if n == MAIN_CLASS)

    @staticmethod
    def available(model_path=MODEL_PATH):
        return Path(model_path).exists()

    def is_main(self, frame):
        probs = self.model(frame, verbose=False)[0].probs
        main_prob = float(probs.data[self.main_index])
        return main_prob >= self.min_confidence, main_prob
