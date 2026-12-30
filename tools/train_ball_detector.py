"""
Trains the ball detector.

The ball is only a few pixels wide, so instead of shrinking whole frames the
model learns from 640x640 crops cut out at full resolution:
  -several crops around the ball at random offsets, and
  -the same number of crops without the ball, mostly around players and
    pitch lines, since heads, boots and line crossings are the usual false hits.

Uses only the images you marked as reviewed in
    python -m tools.label_players --task ball
Images are split into train and val before cropping, so no frame appears in
both. The result is saved to models/ball_detector.pt, where BallDetector picks
it up automatically.

Usage (from the project folder):
    python -m tools.train_ball_detector
    python -m tools.train_ball_detector --epochs 120 --model yolo11m.pt
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from ball_detector import CLASS_NAMES, TILE, TRAINED_MODEL
from pitch import line_mask, pitch_mask

EDGE_MARGIN = 16


def load_balls(path, w, h):
    balls = []
    if path.exists():
        for line in path.read_text().split("\n"):
            if line.strip():
                _, cx, cy, bw, bh = map(float, line.split())
                cx, cy, bw, bh = cx * w, cy * h, bw * w, bh * h
                balls.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return balls


def load_players(path):
    if not path.exists():
        return []
    return [tuple(map(float, line.split())) for line in path.read_text().split("\n") if line.strip()]


def clamp_origin(x, y, w, h):
    return int(np.clip(x, 0, max(w - TILE, 0))), int(np.clip(y, 0, max(h - TILE, 0)))


def positive_origin(ball, w, h, rng):
    x1, y1, x2, y2 = ball
    lo_x, hi_x = x2 + EDGE_MARGIN - TILE, x1 - EDGE_MARGIN
    lo_y, hi_y = y2 + EDGE_MARGIN - TILE, y1 - EDGE_MARGIN
    return clamp_origin(rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y), w, h)


def negative_origin(frame, players, lines, w, h, rng):
    pick = rng.random()
    if pick < 0.5 and players:
        x1, y1, x2, y2 = rng.choice(players)
        cx, cy = rng.uniform(x1, x2), rng.uniform(y1, y2)
    elif pick < 0.75 and len(lines):
        cy, cx = lines[rng.randrange(len(lines))]
    else:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    jitter = TILE / 4
    return clamp_origin(cx - TILE / 2 + rng.uniform(-jitter, jitter), cy - TILE / 2 + rng.uniform(-jitter, jitter), w, h)


def contains_ball(origin, balls):
    ox, oy = origin
    return any(ox - EDGE_MARGIN < (b[0] + b[2]) / 2 < ox + TILE + EDGE_MARGIN
               and oy - EDGE_MARGIN < (b[1] + b[3]) / 2 < oy + TILE + EDGE_MARGIN for b in balls)


def write_crop(out, name, frame, origin, balls):
    ox, oy = origin
    crop = frame[oy:oy + TILE, ox:ox + TILE]
    ch, cw = crop.shape[:2]
    lines = []
    for x1, y1, x2, y2 in balls:
        x1, x2 = np.clip([x1 - ox, x2 - ox], 0, cw)
        y1, y2 = np.clip([y1 - oy, y2 - oy], 0, ch)
        if x2 - x1 > 1 and y2 - y1 > 1:
            lines.append(f"0 {(x1 + x2) / 2 / cw:.6f} {(y1 + y2) / 2 / ch:.6f} {(x2 - x1) / cw:.6f} {(y2 - y1) / ch:.6f}")
    cv2.imwrite(str(out / "images" / f"{name}.jpg"), crop)
    (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def build_crops(root, image_paths, out, crops_per_image, rng):
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)
    counts = {"ball": 0, "empty": 0}
    for path in image_paths:
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        balls = load_balls(root / "labels" / f"{path.stem}.txt", w, h)
        players = load_players(root / "players" / f"{path.stem}.txt")
        lines = np.argwhere(line_mask(frame, pitch_mask(frame)))

        for i in range(crops_per_image):
            if balls:
                write_crop(out, f"{path.stem}_p{i}", frame, positive_origin(rng.choice(balls), w, h, rng), balls)
                counts["ball"] += 1
            for _ in range(10):
                origin = negative_origin(frame, players, lines, w, h, rng)
                if not contains_ball(origin, balls):
                    write_crop(out, f"{path.stem}_n{i}", frame, origin, [])
                    counts["empty"] += 1
                    break
    return counts


def write_dataset(root, out, val_fraction, crops_per_image, seed=0):
    reviewed_file = root / "reviewed.txt"
    if not reviewed_file.exists():
        raise SystemExit("No reviewed images yet. Run: python -m tools.label_players --task ball")
    images = [root / "images" / f"{n}.jpg" for n in sorted(reviewed_file.read_text().split())]
    images = [p for p in images if p.exists()]

    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(int(len(images) * val_fraction), 1)
    if out.exists():
        shutil.rmtree(out)
    for split, paths in (("val", images[:n_val]), ("train", images[n_val:])):
        counts = build_crops(root, paths, out / split, crops_per_image, rng)
        print(f"{split}: {len(paths)} frames -> {counts['ball']} ball crops, {counts['empty']} empty crops")

    yaml_path = out / "data.yaml"
    names_yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    yaml_path.write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\nnames:\n{names_yaml}\n"
    )
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="datasets/ball")
    parser.add_argument("--crops", default="datasets/ball_crops", help="where the crop dataset is written")
    parser.add_argument("--crops-per-image", type=int, default=3)
    parser.add_argument("--model", default="yolo11s.pt", help="starting model")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--save-to", default=str(TRAINED_MODEL), help="where the best weights are copied")
    args = parser.parse_args()

    yaml_path = write_dataset(Path(args.data), Path(args.crops), args.val_fraction, args.crops_per_image)

    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=TILE,
        batch=args.batch,
        device=args.device,
        # Keep zoom augmentation small so the ball never shrinks to nothing.
        scale=0.2,
        degrees=0.0,
        project=str(Path("runs").resolve()),
        name="ball_detector",
        exist_ok=True,
    )

    best = Path(model.trainer.best)
    save_to = Path(args.save_to)
    save_to.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, save_to)
    print(f"Saved {save_to}")


if __name__ == "__main__":
    main()
