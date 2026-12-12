"""
A small window for checking and fixing the boxes in datasets/players before
training the player detector.

Each image opens with its current boxes drawn on it:
    yellow = player, blue = goalkeeper, pink = referee (linesmen count as referee)

Mouse:
    click a box            change its class (player -> goalkeeper -> referee)
    drag on empty space    draw a new box (starts as player)
    right-click a box      delete it

Keys:
    d or space    save and go to the next image (marks this one as reviewed)
    a             save and go back
    1 / 2 / 3     set the box under the mouse to player / goalkeeper / referee
    x             delete the box under the mouse
    z             undo
    q or Esc      save and quit

Only images marked as reviewed are used for training. Progress is kept in
datasets/players/reviewed.txt, so you can quit and pick up where you left off.

Usage (from the project folder):
    python -m tools.label_players
"""

import argparse
from pathlib import Path

import cv2

from player_detector import CLASS_NAMES

COLORS = [(0, 255, 255), (255, 128, 0), (255, 0, 255)]
HEADER = 30
WINDOW = "label players"


def load_boxes(path, w, h):
    boxes = []
    if path.exists():
        for line in path.read_text().split("\n"):
            if line.strip():
                cls, cx, cy, bw, bh = line.split()
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                boxes.append([int(cls), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
    return boxes


def save_boxes(path, boxes, w, h):
    lines = [
        f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
        for cls, x1, y1, x2, y2 in boxes
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


class Labeler:
    def __init__(self, root):
        self.images = sorted((root / "images").glob("*.jpg"))
        if not self.images:
            raise SystemExit(f"No images in {root / 'images'}")
        self.labels = root / "labels"
        self.reviewed_file = root / "reviewed.txt"
        self.reviewed = set(self.reviewed_file.read_text().split()) if self.reviewed_file.exists() else set()

        self.index = next((i for i, p in enumerate(self.images) if p.stem not in self.reviewed), 0)
        self.mouse = (0, 0)
        self.drag_start = None
        self.load()

    def load(self):
        path = self.images[self.index]
        self.image = cv2.imread(str(path))
        self.h, self.w = self.image.shape[:2]
        self.boxes = load_boxes(self.labels / f"{path.stem}.txt", self.w, self.h)
        self.history = []

    def save(self, mark_reviewed=False):
        path = self.images[self.index]
        save_boxes(self.labels / f"{path.stem}.txt", self.boxes, self.w, self.h)
        if mark_reviewed:
            self.reviewed.add(path.stem)
            self.reviewed_file.write_text("\n".join(sorted(self.reviewed)) + "\n")

    def snapshot(self):
        self.history.append([b.copy() for b in self.boxes])

    def box_at(self, x, y):
        hits = [
            (abs((b[3] - b[1]) * (b[4] - b[2])), i)
            for i, b in enumerate(self.boxes)
            if b[1] <= x <= b[3] and b[2] <= y <= b[4]
        ]
        return min(hits)[1] if hits else None

    def on_mouse(self, event, x, y, flags, _):
        y -= HEADER
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            sx, sy = self.drag_start
            self.drag_start = None
            if abs(x - sx) > 4 and abs(y - sy) > 4:
                self.snapshot()
                self.boxes.append([0, min(sx, x), min(sy, y), max(sx, x), max(sy, y)])
            elif (i := self.box_at(x, y)) is not None:
                self.snapshot()
                self.boxes[i][0] = (self.boxes[i][0] + 1) % len(CLASS_NAMES)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.delete_at(x, y)

    def delete_at(self, x, y):
        i = self.box_at(x, y)
        if i is not None:
            self.snapshot()
            del self.boxes[i]

    def set_class_at(self, x, y, cls):
        i = self.box_at(x, y)
        if i is not None:
            self.snapshot()
            self.boxes[i][0] = cls

    def render(self):
        canvas = cv2.copyMakeBorder(self.image, HEADER, 0, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        hovered = self.box_at(*self.mouse)
        for i, (cls, x1, y1, x2, y2) in enumerate(self.boxes):
            thickness = 3 if i == hovered else 1
            cv2.rectangle(canvas, (int(x1), int(y1) + HEADER), (int(x2), int(y2) + HEADER), COLORS[cls], thickness)
        if self.drag_start:
            sx, sy = self.drag_start
            mx, my = self.mouse
            cv2.rectangle(canvas, (sx, sy + HEADER), (mx, my + HEADER), (255, 255, 255), 1)

        name = self.images[self.index].stem
        status = "reviewed" if name in self.reviewed else "new"
        text = (
            f"{self.index + 1}/{len(self.images)}  {status}  done {len(self.reviewed)}   "
            "click=class drag=new right-click/x=delete 1/2/3=P/G/R z=undo d=next a=back q=quit"
        )
        cv2.putText(canvas, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return canvas

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        while True:
            cv2.imshow(WINDOW, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                self.save()
                break
            elif key in (ord("d"), ord(" ")):
                self.save(mark_reviewed=True)
                if self.index < len(self.images) - 1:
                    self.index += 1
                    self.load()
            elif key == ord("a") and self.index > 0:
                self.save()
                self.index -= 1
                self.load()
            elif key in (ord("1"), ord("2"), ord("3")):
                self.set_class_at(*self.mouse, key - ord("1"))
            elif key in (ord("x"), 8, 127):
                self.delete_at(*self.mouse)
            elif key == ord("z") and self.history:
                self.boxes = self.history.pop()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="datasets/players")
    args = parser.parse_args()
    Labeler(Path(args.data)).run()


if __name__ == "__main__":
    main()
