"""
Trains the camera classifier that tells main-camera frames apart from replays,
close-ups and other angles.

It reads the images you sorted in datasets/camera/main and datasets/camera/other,
holds back some of them to measure accuracy, trains a small YOLO classifier,
and saves the result to models/camera_classifier.pt, where the frame validator
picks it up automatically.

Usage (from the project folder):
    python -m tools.train_camera_classifier
    python -m tools.train_camera_classifier --epochs 50
"""

import argparse
import os
import random
import shutil
from pathlib import Path

from ultralytics import YOLO

from camera_classifier import MODEL_PATH

CLASSES = ("main", "other")


def build_split(src, dst, val_fraction, seed=0):
    if dst.exists():
        shutil.rmtree(dst)
    rng = random.Random(seed)
    for cls in CLASSES:
        images = sorted((src / cls).glob("*.jpg"))
        if not images:
            raise SystemExit(f"No images in {src / cls}")
        rng.shuffle(images)
        n_val = max(int(len(images) * val_fraction), 1)
        for split, subset in (("val", images[:n_val]), ("train", images[n_val:])):
            folder = dst / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for img in subset:
                os.link(img, folder / img.name)
        print(f"{cls}: {len(images) - n_val} train, {n_val} val")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="datasets/camera")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    split_dir = Path(args.data + "_split").resolve()
    build_split(Path(args.data), split_dir, args.val_fraction)

    model = YOLO("yolo11n-cls.pt")
    model.train(
        data=str(split_dir),
        epochs=args.epochs,
        imgsz=224,
        device=args.device,
        project=str(Path("runs").resolve()),
        name="camera_classifier",
        exist_ok=True,
    )

    best = Path(model.trainer.best)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    shutil.copy(best, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
