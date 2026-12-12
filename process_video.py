"""
Runs the frame validator over a video and reports which time ranges are valid
wide-angle footage and which are close-ups, replays or cuts.

python process_video.py (checks trim-video.mp4)
python process_video.py my-video.mp4 --step 10
python process_video.py --save-debug debug/ (also saves annotated frames)

yellow = player, blue = goalkeeper, pink = referee
"""

import argparse
import os

import cv2

from frame_validator import FrameValidator


def format_time(seconds):
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:05.2f}"


BOX_COLORS = {"player": (0, 255, 255), "goalkeeper": (255, 128, 0), "referee": (255, 0, 255)}


def annotate(frame, valid, info):
    out = frame.copy()
    for det in info["detections"]:
        x1, y1, x2, y2 = det.box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLORS[det.cls], 2)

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
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if args.save_debug:
        os.makedirs(args.save_debug, exist_ok=True)

    validator = FrameValidator()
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

            if args.save_debug:
                info["mask"] = validator.grass_mask(frame)
                path = os.path.join(args.save_debug, f"{frame_idx:06d}_{'ok' if valid else 'no'}.jpg")
                cv2.imwrite(path, annotate(frame, valid, info))
        frame_idx += 1

    cap.release()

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


if __name__ == "__main__":
    main()
