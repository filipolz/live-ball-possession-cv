"""
Runs the frame validator over a video and reports which time ranges are valid
wide-angle footage and which are close-ups, replays or cuts.

python process_video.py (checks trim-video.mp4)
python process_video.py my-video.mp4 --step 10
python process_video.py --save-debug debug/ (also saves annotated frames)
python process_video.py --ball --save-video debug/ball.mp4 (tracks the ball on every frame)
python process_video.py --teams --ball --save-video debug/teams.mp4 (also sorts players into teams)
python process_video.py --possession --show (live possession board while the video plays, q quits)
python process_video.py --possession --save-video debug/possession.mp4 (the same, saved)

yellow = player, blue = goalkeeper, pink = referee
with --teams: box = shirt colour of their team, 1/2 = team, GK = goalkeeper,
              pink REF = referee, grey ? = no team (doesn't count for possession)
ball: red = detected, orange = predicted (not seen this frame), red line = recent path
"""

import argparse
import os

import cv2

from frame_validator import FrameValidator
from pitch import pitch_mask

WINDOW = "Ball possession"


def format_time(seconds):
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:05.2f}"


BOX_COLORS = {"player": (0, 255, 255), "goalkeeper": (255, 128, 0), "referee": (255, 0, 255)}
BALL_COLORS = {"detected": (0, 0, 255), "predicted": (0, 165, 255)}


def draw_ball(out, state, trail):
    points = [(int(x), int(y)) for x, y in trail]
    for i in range(1, len(points)):
        thickness = 1 + 2 * i // len(points)
        cv2.line(out, points[i - 1], points[i], (0, 0, 255), thickness)
    if state is not None and state.pos is not None:
        center = (int(state.pos[0]), int(state.pos[1]))
        cv2.circle(out, center, 9, BALL_COLORS[state.status], 2)


def team_style(det, team_colors):
    """Box colour and label for someone the team classifier has looked at."""
    if det.cls == "referee":
        return BOX_COLORS["referee"], "REF"
    if det.team is None:
        return (160, 160, 160), "?"
    return team_colors[det.team], ("GK" if det.cls == "goalkeeper" else "") + str(det.team + 1)


def annotate(frame, valid, info, ball=None, trail=(), team_colors=None, show_checks=True):
    """show_checks: also write the validator's results and show the grass mask."""
    out = frame.copy()
    for det in info["detections"]:
        x1, y1, x2, y2 = det.box.astype(int)
        if team_colors is None:
            cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLORS[det.cls], 2)
            continue
        color, label = team_style(det, team_colors)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    draw_ball(out, ball, trail)
    if not show_checks:
        return out

    h, w = out.shape[:2]
    mask = info.get("mask")
    if mask is not None:
        thumb = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), (w // 4, h // 4))
        out[h - thumb.shape[0]:, w - thumb.shape[1]:] = thumb

    color = (0, 200, 0) if valid else (0, 0, 255)
    prob = info["main_camera_prob"]
    camera_text = "not trained" if prob is None else f"{prob:.0%} main"
    lines = [
        "VALID" if valid else "INVALID",
        f"camera {camera_text} ({'ok' if info['camera_ok'] else 'fail'})",
        f"grass {info['grass_ratio']:.0%} ({'ok' if info['grass_ok'] else 'fail'})",
        f"players {info['num_players']}  median box {info['median_box_ratio']:.3%} "
        f"({'ok' if info['players_ok'] else 'fail'})",
    ]
    if ball is not None:
        lines.append(f"ball {ball.status}" + (f" {ball.conf:.2f}" if ball.status == "detected" else ""))
    for i, text in enumerate(lines):
        cv2.putText(out, text, (20, 40 + i * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return out


def build_segments(samples):
    """Merges consecutive samples with the same result into (start, end, valid) ranges."""
    segments = []
    for t, valid in samples:
        if segments and segments[-1][2] == valid:
            segments[-1][1] = t
        else:
            segments.append([t, t, valid])
    return segments


def main():
    parser = argparse.ArgumentParser(description="Find valid wide-angle segments in match footage.")
    parser.add_argument("video", nargs="?", default="trim-video.mp4")
    parser.add_argument("--step", type=int, default=5, help="check every Nth frame")
    parser.add_argument("--save-debug", metavar="DIR", help="save annotated sampled frames here")
    parser.add_argument("--save-video", metavar="PATH", help="save an annotated video of the sampled frames")
    parser.add_argument("--ball", action="store_true", help="track the ball (checks every frame)")
    parser.add_argument("--teams", action="store_true", help="sort players into teams by shirt colour")
    parser.add_argument("--possession", action="store_true",
                        help="count possession and draw the board (turns on --ball and --teams)")
    parser.add_argument("--possession-frames", type=int, metavar="N",
                        help="frames in a row a team must be closest to the ball to win possession")
    parser.add_argument("--swap-teams", action="store_true", help="put team 2 on the left of the board")
    parser.add_argument("--show", action="store_true", help="show the annotated video while it is processed")
    parser.add_argument("--ball-model", help="ball weights (default models/ball_detector.pt)")
    args = parser.parse_args()
    if args.possession:
        args.ball = args.teams = True

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if args.save_debug:
        os.makedirs(args.save_debug, exist_ok=True)

    validator = FrameValidator()
    tracker = camera = None
    ball_counts = {"detected": 0, "predicted": 0, "lost": 0}
    if args.ball:
        from ball_detector import BallDetector
        from ball_tracker import BallTracker
        from camera_motion import CameraMotion

        args.step = 1
        tracker = BallTracker(BallDetector(args.ball_model))
        camera = CameraMotion()

    teams = None
    team_counts = {"team 1": 0, "team 2": 0, "referee": 0, "no team": 0}
    if args.teams:
        from team_classifier import TeamClassifier

        teams = TeamClassifier()

    possession = board = None
    if args.possession:
        from possession import PossessionTracker
        from possession_board import PossessionBoard

        settings = {"frames_to_win": args.possession_frames} if args.possession_frames else {}
        possession = PossessionTracker(**settings)
        board = PossessionBoard(team_order=(1, 0) if args.swap_teams else (0, 1))

    writer = None
    samples = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % args.step == 0:
            valid, info = validator.is_valid(frame)
            t = frame_idx / fps
            samples.append((t, valid))

            ball = None
            if tracker is not None:
                if valid:
                    mask = pitch_mask(frame, validator.grass_mask(frame))
                    motion = camera.update(frame, info["detections"], mask)
                    ball = tracker.update(frame, info["detections"], mask, motion)
                    ball_counts[ball.status] += 1
                else:
                    tracker.reset()
                    camera.reset()

            if teams is not None and valid:
                grass = validator.grass_mask(frame)
                teams.update(frame, info["detections"], cv2.bitwise_and(grass, pitch_mask(frame, grass)))
                if teams.ready:
                    for det in info["detections"]:
                        if det.team is not None:
                            team_counts[f"team {det.team + 1}"] += 1
                        else:
                            team_counts["referee" if det.cls == "referee" else "no team"] += 1

            # Not called on invalid frames, which pauses the count and the clock.
            if possession is not None and valid:
                possession.update(ball.pos, info["detections"])

            if args.save_debug or args.save_video or args.show:
                info["mask"] = validator.grass_mask(frame)
                trail = tracker.trail if tracker is not None else ()
                annotated = annotate(
                    frame, valid, info, ball, trail, teams.team_colors if teams is not None else None,
                    show_checks=possession is None,
                )
                if board is not None:
                    board.draw(annotated, possession.percentages, teams.team_colors)
                if args.save_debug:
                    path = os.path.join(args.save_debug, f"{frame_idx:06d}_{'ok' if valid else 'no'}.jpg")
                    cv2.imwrite(path, annotated)
                if args.save_video:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        os.makedirs(os.path.dirname(args.save_video) or ".", exist_ok=True)
                        writer = cv2.VideoWriter(
                            args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps / args.step, (w, h)
                        )
                    writer.write(annotated)
                if args.show:
                    cv2.imshow(WINDOW, annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    if not samples:
        raise SystemExit("No frames read from video.")

    segments = build_segments(samples)
    sample_gap = args.step / fps
    valid_time = 0.0
    print(f"\n{'start':>9}  {'end':>9}  result")
    for start, end, valid in segments:
        end += sample_gap
        if valid:
            valid_time += end - start
        print(f"{format_time(start)}  {format_time(end)}  {'VALID' if valid else 'invalid'}")

    total = frame_idx / fps
    print(f"\nValid footage: {format_time(valid_time)} of {format_time(total)} "
          f"({valid_time / total:.0%})")

    tracked = sum(ball_counts.values())
    if tracked:
        print("Ball on valid frames: " + ", ".join(
            f"{status} {count / tracked:.0%}" for status, count in ball_counts.items()
        ))

    sorted_people = sum(team_counts.values())
    if sorted_people:
        print("People on valid frames: " + ", ".join(
            f"{name} {count / sorted_people:.0%}" for name, count in team_counts.items()
        ))
    elif teams is not None:
        print("Teams: not enough shirts seen to learn the two kits.")

    if possession is not None:
        print("Possession: " + ", ".join(
            f"team {team + 1} {share}% ({format_time(possession.frames[team] / fps)})"
            for team, share in enumerate(possession.percentages)
        ))


if __name__ == "__main__":
    main()
