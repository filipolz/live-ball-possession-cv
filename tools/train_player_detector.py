"""
Trains the player / goalkeeper / referee detector.

Uses only the images you marked as reviewed in tools/label_players.py, holds
back some of them to measure accuracy, fine-tunes a YOLO model at full
resolution (so small, distant players are still visible), and saves the result
to models/player_detector.pt, where PlayerDetector picks it up automatically.

Usage (from the project folder):
    python -m tools.train_player_detector
    python -m tools.train_player_detector --epochs 100 --model yolo11m.pt
"""

import argparse
import random
import shutil
from pathlib import Path

from ultralytics import YOLO

from player_detector import CLASS_NAMES, TRAINED_MODEL


def write_dataset_files(root, val_fraction, seed=0):
    reviewed_file = root / "reviewed.txt"
    if not reviewed_file.exists():
        raise SystemExit("No reviewed images yet. Run: python -m tools.label_players")
    names = sorted(reviewed_file.read_text().split())
    images = [(root / "images" / f"{n}.jpg").resolve() for n in names]
    images = [p for p in images if p.exists()]

    random.Random(seed).shuffle(images)
    n_val = max(int(len(images) * val_fraction), 1)
    (root / "val.txt").write_text("\n".join(map(str, images[:n_val])) + "\n")
    (root / "train.txt").write_text("\n".join(map(str, images[n_val:])) + "\n")
    print(f"{len(images) - n_val} train, {n_val} val")

    yaml_path = root / "data.yaml"
    names_yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    yaml_path.write_text(
        f"path: {root.resolve()}\ntrain: train.txt\nval: val.txt\nnames:\n{names_yaml}\n"
    )
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="datasets/players")
    parser.add_argument("--model", default="yolo11s.pt", help="starting model")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    yaml_path = write_dataset_files(Path(args.data), args.val_fraction)

    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=1280,
        batch=args.batch,
        device=args.device,
        project=str(Path("runs").resolve()),
        name="player_detector",
        exist_ok=True,
    )

    best = Path(model.trainer.best)
    TRAINED_MODEL.parent.mkdir(exist_ok=True)
    shutil.copy(best, TRAINED_MODEL)
    print(f"Saved {TRAINED_MODEL}")


if __name__ == "__main__":
    main()
