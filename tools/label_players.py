"""
A small window for checking and fixing boxes before training a detector.

Two tasks:

--task players (default), for datasets/players:
    yellow = player, blue = goalkeeper, pink = referee (linesmen count as referee)

    Mouse:
        click a box            change its class (player -> goalkeeper -> referee)
        drag on empty space    draw a new box (starts as player)
        right-click a box      delete it
    Keys:
        1 / 2 / 3     set the box under the mouse to player / goalkeeper / referee

--task ball, for datasets/ball (or --data datasets/ball_eval):
    red = ball. A zoomed view of the area under the mouse is shown in the
    corner, because the ball is only a few pixels wide.

    Mouse:
        click anywhere         put the ball there (replaces the old box)
        drag                   draw the ball box by hand
        right-click the box    delete it
    Keys:
        n             ball not visible: clear the box, save, go to the next image

Keys for both:
    d or space    save and go to the next image (marks this one as reviewed)
    a             save and go back
    x             delete the box under the mouse
    z             undo
    q or Esc      save and quit

Only images marked as reviewed are used for training. Progress is kept in
reviewed.txt inside the dataset folder, so you can quit and pick up where you
left off.

Usage (from the project folder):
    python -m tools.label_players
    python -m tools.label_players --task ball
    python -m tools.label_players --task ball --data datasets/ball_eval
"""

import argparse
from pathlib import Path

import cv2

from ball_detector import CLASS_NAMES as BALL_CLASSES
from player_detector import CLASS_NAMES as PLAYER_CLASSES

HEADER = 30
WINDOW = "label"

TASKS = {
    "players": {
        "classes": PLAYER_CLASSES,
        "colors": [(0, 255, 255), (255, 128, 0), (255, 0, 255)],
        "data": "datasets/players",
        "help": "click=class drag=new right-click/x=delete 1/2/3=P/G/R z=undo d=next a=back q=quit",
    },
    "ball": {
        "classes": BALL_CLASSES,
        "colors": [(0, 0, 255)],
        "data": "datasets/ball",
        "help": "click=place drag=box right-click/x=delete n=no ball z=undo d=next a=back q=quit",
    },
}

ZOOM_RADIUS = 24
ZOOM_SCALE = 6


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
    def __init__(self, root, task="players", ball_size=10):
        config = TASKS[task]
        self.classes = config["classes"]
        self.colors = config["colors"]
        self.help = config["help"]
        self.ball_mode = task == "ball"
        self.ball_size = ball_size

        self.images = sorted((root / "images").glob("*.jpg"))
        if not self.images:
            raise SystemExit(f"No images in {root / 'images'}")
        self.labels = root / "labels"
        self.labels.mkdir(exist_ok=True)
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
            dragged = abs(x - sx) > 4 and abs(y - sy) > 4
            if dragged:
                self.snapshot()
                if self.ball_mode:
                    self.boxes = []
                self.boxes.append([0, min(sx, x), min(sy, y), max(sx, x), max(sy, y)])
            elif self.ball_mode:
                self.snapshot()
                r = self.ball_size / 2
                self.boxes = [[0, x - r, y - r, x + r, y + r]]
            elif (i := self.box_at(x, y)) is not None:
                self.snapshot()
                self.boxes[i][0] = (self.boxes[i][0] + 1) % len(self.classes)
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

    def draw_zoom(self, canvas):
        mx, my = self.mouse
        r = ZOOM_RADIUS
        x1, y1 = max(mx - r, 0), max(my - r + HEADER, HEADER)
        patch = canvas[y1:y1 + 2 * r, x1:x1 + 2 * r]
        if patch.size == 0:
            return
        zoom = cv2.resize(patch, None, fx=ZOOM_SCALE, fy=ZOOM_SCALE, interpolation=cv2.INTER_NEAREST)
        zh, zw = zoom.shape[:2]
        # Put the zoom in the corner furthest from the mouse.
        ox = 10 if mx > self.w / 2 else self.w - zw - 10
        oy = HEADER + 10 if my > self.h / 2 else HEADER + self.h - zh - 10
        canvas[oy:oy + zh, ox:ox + zw] = zoom
        cx, cy = ox + (mx - x1) * ZOOM_SCALE, oy + (my + HEADER - y1) * ZOOM_SCALE
        cv2.drawMarker(canvas, (int(cx), int(cy)), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.rectangle(canvas, (ox, oy), (ox + zw, oy + zh), (255, 255, 255), 1)

    def render(self):
        canvas = cv2.copyMakeBorder(self.image, HEADER, 0, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        hovered = self.box_at(*self.mouse)
        for i, (cls, x1, y1, x2, y2) in enumerate(self.boxes):
            thickness = 3 if i == hovered and not self.ball_mode else 1
            cv2.rectangle(canvas, (int(x1), int(y1) + HEADER), (int(x2), int(y2) + HEADER), self.colors[cls], thickness)
        if self.drag_start:
            sx, sy = self.drag_start
            mx, my = self.mouse
            cv2.rectangle(canvas, (sx, sy + HEADER), (mx, my + HEADER), (255, 255, 255), 1)
        if self.ball_mode:
            self.draw_zoom(canvas)

        name = self.images[self.index].stem
        status = "reviewed" if name in self.reviewed else "new"
        text = f"{self.index + 1}/{len(self.images)}  {status}  done {len(self.reviewed)}   {self.help}"
        cv2.putText(canvas, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return canvas

    def next_image(self):
        if self.index < len(self.images) - 1:
            self.index += 1
            self.load()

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
                self.next_image()
            elif key == ord("n") and self.ball_mode:
                self.snapshot()
                self.boxes = []
                self.save(mark_reviewed=True)
                self.next_image()
            elif key == ord("a") and self.index > 0:
                self.save()
                self.index -= 1
                self.load()
            elif not self.ball_mode and key in (ord("1"), ord("2"), ord("3")):
                self.set_class_at(*self.mouse, key - ord("1"))
            elif key in (ord("x"), 8, 127):
                self.delete_at(*self.mouse)
            elif key == ord("z") and self.history:
                self.boxes = self.history.pop()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, default="players")
    parser.add_argument("--data", help="dataset folder (default depends on --task)")
    parser.add_argument("--ball-size", type=int, default=10, help="box size in pixels for a clicked ball")
    args = parser.parse_args()
    Labeler(Path(args.data or TASKS[args.task]["data"]), args.task, args.ball_size).run()


if __name__ == "__main__":
    main()
