"""
Shared helper for the dataset scripts: reads a video and hands back one frame
every few seconds, along with its frame number.
"""

import cv2


def sample_frames(video_path, every_seconds):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(every_seconds * fps)), 1)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_idx = 0
    while True:
        if frame_idx % step == 0:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame_idx, total, frame
        elif not cap.grab():
            break
        frame_idx += 1
    cap.release()
