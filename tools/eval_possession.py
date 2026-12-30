"""
Tries out the possession rule with different settings on real footage.

The slow part (finding players, teams and the ball) runs once and is saved.
After that the rule can be replayed with any settings in under a second.

Prints, for every combination of settings, each team's share and how often
possession changed, and for the first combination when each change happened,
so it can be checked against the video.

Usage (from the project folder):
    python -m tools.eval_possession
    python -m tools.eval_possession --frames 40 25 15 --distance 1.0 --gap 25
    python -m tools.eval_possession other.mp4 --tracks debug/other_tracks.pkl
"""

import argparse
import itertools
import pickle
from pathlib import Path

import cv2

from possession import PossessionTracker


def record(video):
    """Runs everything before the possession rule. One (ball, detections) per frame, None if invalid."""
    from ball_detector import BallDetector
    from ball_tracker import BallTracker
    from camera_motion import CameraMotion
    from frame_validator import FrameValidator
    from pitch import pitch_mask
    from team_classifier import TeamClassifier

    validator, camera, teams = FrameValidator(), CameraMotion(), TeamClassifier()
    tracker = BallTracker(BallDetector())
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        valid, info = validator.is_valid(frame)
        if valid:
            people = info["detections"]
            grass = validator.grass_mask(frame)
            mask = pitch_mask(frame, grass)
            ball = tracker.update(frame, people, mask, camera.update(frame, people, mask))
            teams.update(frame, people, cv2.bitwise_and(grass, mask))
            ball.candidates = []
            rows.append((ball, people))
        else:
            tracker.reset()
            camera.reset()
            rows.append(None)
        print(f"\r{len(rows)} frames", end="", flush=True)
    print()
    return {"fps": fps, "rows": rows, "team_colors": teams.team_colors}


def replay(tracks, **settings):
    """Runs the rule. Returns the tracker and the changes as (frame, team)."""
    rule = PossessionTracker(**settings)
    changes, last = [], None
    for i, row in enumerate(tracks["rows"]):
        if row is None:
            continue
        ball, people = row
        team = rule.update(ball.pos, people)
        if team != last:
            changes.append((i, team))
            last = team
    return rule, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", default="trim-video.mp4")
    parser.add_argument("--tracks", default="debug/tracks.pkl", help="saved detections, made if missing")
    parser.add_argument("--frames", type=int, nargs="+", default=[25, 40, 15])
    parser.add_argument("--distance", type=float, nargs="+", default=[1.0])
    parser.add_argument("--gap", type=int, nargs="+", default=[25])
    args = parser.parse_args()

    path = Path(args.tracks)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(record(args.video)))
    tracks = pickle.loads(path.read_bytes())

    first_changes = None
    print(f"{'frames':>6} {'distance':>8} {'gap':>4}   team 1  team 2  changes")
    for frames, distance, gap in itertools.product(args.frames, args.distance, args.gap):
        rule, changes = replay(tracks, frames_to_win=frames, max_distance=distance, max_gap=gap)
        a, b = rule.percentages
        print(f"{frames:>6} {distance:>8} {gap:>4}   {a:>5}%  {b:>5}%  {len(changes):>7}")
        if first_changes is None:
            first_changes = changes

    print("\nChanges with the first settings:")
    for frame, team in first_changes:
        print(f"  {frame / tracks['fps']:7.2f}s  team {team + 1}")


if __name__ == "__main__":
    main()
