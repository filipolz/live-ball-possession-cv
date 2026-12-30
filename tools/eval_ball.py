"""
Measures the ball detector and tracker on the held-out evaluation clip.

The clip is every frame of one continuous stretch of footage (made with
tools/extract_ball_frames.py --clip), labelled with
    python -m tools.label_players --task ball --data datasets/ball_eval
Frames are run through the full pipeline in order: frame validator, camera
motion, ball tracker. Only reviewed frames that the validator accepts count
towards the scores; frames it rejects reset the tracker, as they would live.

Reported:
    detector precision / recall   best full-frame candidate per frame, a hit is
                                  within --tol pixels of the labelled ball
    tracker coverage              share of frames with a visible ball where the
                                  tracker's position is within --tol pixels
    mean error                    pixels, over frames with a ball and a position
    longest miss                  longest run of visible-ball frames the tracker missed
    longest false track           longest run of frames the tracker reported a
                                  position more than --false-tol pixels from the ball
    tracker FPS                   camera motion + ball tracking only (player
                                  detection runs anyway for the validator)

Usage (from the project folder):
    python -m tools.eval_ball
    python -m tools.eval_ball --model runs/ball_detector/weights/last.pt
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from ball_detector import TRAINED_MODEL, BallDetector
from ball_tracker import BallTracker
from camera_motion import CameraMotion
from frame_validator import FrameValidator
from pitch import pitch_mask

TARGET_COVERAGE = 0.90
TARGET_FALSE_SECONDS = 1.0
TARGET_FPS = 25.0


def load_center(path, w, h):
    if not path.exists():
        return None
    for line in path.read_text().split("\n"):
        if line.strip():
            _, cx, cy, _, _ = map(float, line.split())
            return cx * w, cy * h
    return None


def longest_run(flags):
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="datasets/ball_eval")
    parser.add_argument("--model", default=str(TRAINED_MODEL))
    parser.add_argument("--tol", type=float, default=10.0, help="pixels for a hit")
    parser.add_argument("--false-tol", type=float, default=30.0, help="pixels for a false track")
    parser.add_argument("--fps", type=float, default=25.0, help="video frame rate")
    args = parser.parse_args()

    root = Path(args.data)
    images = sorted((root / "images").glob("*.jpg"))
    reviewed_file = root / "reviewed.txt"
    reviewed = set(reviewed_file.read_text().split()) if reviewed_file.exists() else set()
    if not reviewed:
        raise SystemExit(f"No reviewed frames in {root}. Label them with: "
                         f"python -m tools.label_players --task ball --data {root}")

    validator = FrameValidator()
    detector = BallDetector(args.model)
    tracker = BallTracker(detector)
    camera = CameraMotion()

    rows = []  # (gt, detector_best, tracker_pos) for scored frames
    track_time = 0.0
    tracked_frames = 0

    for i, path in enumerate(images):
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        valid, info = validator.is_valid(frame)
        if not valid:
            tracker.reset()
            camera.reset()
            continue

        players = info["detections"]
        mask = pitch_mask(frame, validator.grass_mask(frame))
        start = time.perf_counter()
        motion = camera.update(frame, players, mask)
        state = tracker.update(frame, players, mask, motion)
        track_time += time.perf_counter() - start
        tracked_frames += 1

        if path.stem in reviewed:
            gt = load_center(root / "labels" / f"{path.stem}.txt", w, h)
            candidates = detector.detect_full(frame, players, mask)
            best = max(candidates, key=lambda c: c.conf).center if candidates else None
            rows.append((gt, best, state.pos))
        print(f"\r{i + 1}/{len(images)}", end="", flush=True)
    print()

    if not rows:
        raise SystemExit("No reviewed frames passed the frame validator.")

    tp = sum(1 for gt, det, _ in rows if gt and det and dist(gt, det) <= args.tol)
    fp = sum(1 for gt, det, _ in rows if det and not (gt and dist(gt, det) <= args.tol))
    visible = [(gt, pos) for gt, _, pos in rows if gt]
    hits = [pos is not None and dist(gt, pos) <= args.tol for gt, pos in visible]
    errors = [dist(gt, pos) for gt, pos in visible if pos is not None]
    false_flags = [pos is not None and (gt is None or dist(gt, pos) > args.false_tol) for gt, _, pos in rows]

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(visible) if visible else 0.0
    coverage = sum(hits) / len(hits) if hits else 0.0
    longest_false = longest_run(false_flags) / args.fps
    fps = tracked_frames / track_time if track_time else 0.0

    print(f"scored frames        {len(rows)} ({len(visible)} with the ball visible)")
    print(f"detector precision   {precision:.1%}")
    print(f"detector recall      {recall:.1%}")
    print(f"tracker coverage     {coverage:.1%}  (target {TARGET_COVERAGE:.0%})")
    print(f"mean error           {np.mean(errors):.1f} px" if errors else "mean error           n/a")
    print(f"longest miss         {longest_run([not h for h in hits])} frames")
    print(f"longest false track  {longest_false:.2f} s  (target <= {TARGET_FALSE_SECONDS:.0f} s)")
    print(f"tracker FPS          {fps:.1f}  (target >= {TARGET_FPS:.0f})")

    passed = coverage >= TARGET_COVERAGE and longest_false <= TARGET_FALSE_SECONDS and fps >= TARGET_FPS
    print("\nTargets met." if passed else "\nTargets not met yet.")


if __name__ == "__main__":
    main()
