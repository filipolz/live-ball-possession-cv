"""
Builds the images for the ball detector.

Two modes:

Training frames (default): reads sample-video.mp4, keeps one valid
main-camera frame every few seconds, and every so often also keeps a short
burst of consecutive frames so the set includes a motion-blurred ball.
Saved to datasets/ball.

Evaluation clip (--clip): saves every frame of one continuous stretch of
footage, so the tracker can be measured on it. Saved to datasets/ball_eval.
Never use this footage for training.

Each frame gets a first-guess ball box: from models/ball_detector.pt once it
exists, otherwise from the stock COCO "sports ball" class in yolo11x.pt, which
misses a lot. Fix them with:
    python -m tools.label_players --task ball
    python -m tools.label_players --task ball --data datasets/ball_eval

The player boxes found in each frame are saved too (datasets/.../players),
so training can cut "no ball" crops around players, which look most like a ball.

trim-video.mp4 is the first 151 seconds of sample-video.mp4, so leave that
part out of training and take the evaluation clip from it.

Usage (from the project folder):
    python -m tools.extract_ball_frames --exclude 0 151
    python -m tools.extract_ball_frames --every 3 --burst 5 --burst-every 30
    python -m tools.extract_ball_frames --clip 60 --frames 300
"""

import argparse
from pathlib import Path

import cv2

from ball_detector import TRAINED_MODEL, BallDetector, CocoBallDetector
from frame_validator import FrameValidator
from pitch import pitch_mask


def write_ball_label(path, candidates, width, height):
    lines = []
    if candidates:
        x1, y1, x2, y2 = candidates[0].box
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def write_players(path, detections):
    lines = [" ".join(f"{v:.1f}" for v in det.box) for det in detections]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


class FrameSaver:
    def __init__(self, out, labeler, validator):
        self.images = out / "images"
        self.labels = out / "labels"
        self.players = out / "players"
        for d in (self.images, self.labels, self.players):
            d.mkdir(parents=True, exist_ok=True)
        self.labeler = labeler
        self.validator = validator
        self.saved = 0

    def exists(self, name):
        return (self.images / f"{name}.jpg").exists()

    def save(self, name, frame, require_valid=True):
        valid, info = self.validator.is_valid(frame)
        if require_valid and not valid:
            return False
        players = info["detections"]
        candidates = self.labeler.detect_full(frame, players, pitch_mask(frame)) if valid else []
        h, w = frame.shape[:2]
        cv2.imwrite(str(self.images / f"{name}.jpg"), frame)
        write_ball_label(self.labels / f"{name}.txt", candidates, w, h)
        write_players(self.players / f"{name}.txt", players)
        self.saved += 1
        return True


def extract_training(cap, stem, saver, every, burst, burst_every, exclude=None):
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(int(round(every * fps)), 1)
    burst_step = max(int(round(burst_every * fps)), 1)
    excluded = range(int(exclude[0] * fps), int(exclude[1] * fps)) if exclude else range(0)
    next_burst = 0
    burst_left = 0
    frame_idx = 0

    while True:
        if frame_idx in excluded:
            burst_left = 0
            if not cap.grab():
                break
            frame_idx += 1
            continue
        sample_point = frame_idx % step == 0
        if not (sample_point or burst_left):
            if not cap.grab():
                break
            frame_idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break

        name = f"{stem}_{frame_idx:07d}"
        if burst_left:
            burst_left -= 1
            if not saver.exists(name) and not saver.save(name, frame):
                burst_left = 0
        elif saver.exists(name) or saver.save(name, frame):
            if frame_idx >= next_burst and burst > 1:
                burst_left = burst - 1
                next_burst = frame_idx + burst_step

        print(f"\r{frame_idx}/{total}  saved={saver.saved}", end="", flush=True)
        frame_idx += 1


def extract_clip(cap, stem, saver, start_seconds, n_frames):
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    start = int(round(start_seconds * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for frame_idx in range(start, start + n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        name = f"{stem}_{frame_idx:07d}"
        if not saver.exists(name):
            saver.save(name, frame, require_valid=False)
        print(f"\r{frame_idx - start + 1}/{n_frames}", end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", help="default: sample-video.mp4, or trim-video.mp4 with --clip")
    parser.add_argument("--every", type=float, default=3.0, help="seconds between sampled frames")
    parser.add_argument("--burst", type=int, default=5, help="consecutive frames per burst")
    parser.add_argument("--burst-every", type=float, default=30.0, help="seconds between bursts")
    parser.add_argument(
        "--exclude", type=float, nargs=2, metavar=("START", "END"),
        help="seconds of the video to leave out of training (e.g. the part trim-video.mp4 was cut from)",
    )
    parser.add_argument("--clip", type=float, metavar="SECONDS", help="save a continuous clip starting here")
    parser.add_argument("--frames", type=int, default=300, help="clip length in frames")
    parser.add_argument("--out", help="default: datasets/ball, or datasets/ball_eval with --clip")
    args = parser.parse_args()

    clip_mode = args.clip is not None
    video = args.video or ("trim-video.mp4" if clip_mode else "sample-video.mp4")
    out = Path(args.out or ("datasets/ball_eval" if clip_mode else "datasets/ball"))

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {video}")

    labeler = BallDetector() if TRAINED_MODEL.exists() else CocoBallDetector()
    saver = FrameSaver(out, labeler, FrameValidator())
    stem = Path(video).stem

    if clip_mode:
        extract_clip(cap, stem, saver, args.clip, args.frames)
    else:
        extract_training(cap, stem, saver, args.every, args.burst, args.burst_every, args.exclude)
    cap.release()

    data_arg = "" if out == Path("datasets/ball") else f" --data {out}"
    print(f"\nSaved {saver.saved} frames to {out / 'images'}. "
          f"Review them with: python -m tools.label_players --task ball{data_arg}")


if __name__ == "__main__":
    main()
