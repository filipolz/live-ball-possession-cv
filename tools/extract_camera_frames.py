"""
Builds the training images for the camera classifier.

Takes one frame every few seconds from a match video and sorts it into
datasets/camera/main (looks like the main wide camera) or datasets/camera/other
(replays, close-ups, other angles, graphics) using the grass + player-size
checks. That first sort is only a guess - look through both folders and move
any wrong images into the right one before training.

Usage (from the project folder):
    python -m tools.extract_camera_frames
    python -m tools.extract_camera_frames other-match.mp4 --every 2
"""

import argparse
from pathlib import Path

import cv2

from frame_validator import FrameValidator
from tools.video_frames import sample_frames

SAVE_SIZE = (640, 360)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", default="sample-video.mp4")
    parser.add_argument("--every", type=float, default=3.0, help="seconds between saved frames")
    parser.add_argument("--out", default="datasets/camera")
    args = parser.parse_args()

    out = Path(args.out)
    for name in ("main", "other"):
        (out / name).mkdir(parents=True, exist_ok=True)

    validator = FrameValidator(use_camera_classifier=False)
    stem = Path(args.video).stem
    counts = {"main": 0, "other": 0}

    for frame_idx, total, frame in sample_frames(args.video, args.every):
        filename = f"{stem}_{frame_idx:07d}.jpg"
        if (out / "main" / filename).exists() or (out / "other" / filename).exists():
            continue

        valid, _ = validator.is_valid(frame)
        label = "main" if valid else "other"
        cv2.imwrite(str(out / label / filename), cv2.resize(frame, SAVE_SIZE))
        counts[label] += 1
        print(f"\r{frame_idx}/{total}  main={counts['main']} other={counts['other']}", end="", flush=True)

    print(f"\nSaved to {out}/main and {out}/other. Review both folders before training.")


if __name__ == "__main__":
    main()
