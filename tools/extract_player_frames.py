"""
Builds the training images for the player / goalkeeper / referee detector.

Takes one frame every few seconds from a match video, keeps only valid
main-camera frames, and saves them full size to datasets/players/images.
A large, slow, but accurate YOLO model then draws a first guess of the boxes
and saves them to datasets/players/labels.

Those first guesses call everyone a "player" and will miss or add some people.
Fix them with tools/label_players.py before training. Label linesmen as
referees - they are removed after detection, not during training.

Usage (from the project folder):
    python -m tools.extract_player_frames
    python -m tools.extract_player_frames other-match.mp4 --every 10
"""

import argparse
from pathlib import Path

import cv2

from frame_validator import FrameValidator
from player_detector import CLASS_NAMES, TRAINED_MODEL, PlayerDetector
from tools.video_frames import sample_frames


def write_labels(path, detections, width, height):
    lines = []
    for det in detections:
        x1, y1, x2, y2 = det.box
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{CLASS_NAMES.index(det.cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", default="sample-video.mp4")
    parser.add_argument("--every", type=float, default=15.0, help="seconds between saved frames")
    parser.add_argument("--out", default="datasets/players")
    parser.add_argument(
        "--label-model",
        default=str(TRAINED_MODEL) if TRAINED_MODEL.exists() else "yolo11x.pt",
        help="model used to pre-draw boxes",
    )
    args = parser.parse_args()

    images, labels = Path(args.out) / "images", Path(args.out) / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)

    labeler = PlayerDetector(model_path=args.label_model, conf=0.2, linesman_edge_ratio=0)
    validator = FrameValidator(detector=labeler)
    stem = Path(args.video).stem
    saved = 0

    for frame_idx, total, frame in sample_frames(args.video, args.every):
        name = f"{stem}_{frame_idx:07d}"
        if (images / f"{name}.jpg").exists():
            continue

        valid, info = validator.is_valid(frame)
        if not valid:
            continue

        cv2.imwrite(str(images / f"{name}.jpg"), frame)
        h, w = frame.shape[:2]
        write_labels(labels / f"{name}.txt", info["detections"], w, h)
        saved += 1
        print(f"\r{frame_idx}/{total}  saved={saved}", end="", flush=True)

    print(f"\nSaved {saved} frames to {images}. Review them with: python -m tools.label_players")


if __name__ == "__main__":
    main()
