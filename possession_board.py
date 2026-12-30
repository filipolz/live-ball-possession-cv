"""
Draws the live possession board onto a frame:

    | 39%   BALL POSSESSION   61% |

The thin strip at each end is that team's shirt colour, so it is clear whose
number is whose.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (84, 20, 30)  # BGR, dark blue
TEXT_COLOR = (255, 255, 255)
NO_TEAM_COLOR = (160, 160, 160)
FONTS = [  # (file, face within the file), the first one installed is used
    ("/System/Library/Fonts/Avenir Next.ttc", 2),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
    ("C:/Windows/Fonts/segoeuib.ttf", 0),
    ("DejaVuSans-Bold.ttf", 0),
]
SCALE = 3  # drawn this much bigger, then shrunk, for smooth text


def load_font(size):
    for path, index in FONTS:
        try:
            return ImageFont.truetype(path, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size)


class PossessionBoard:
    """team_order: which team (0 or 1) is on the left and which on the right."""

    def __init__(self, team_order=(0, 1), width_ratio=0.34, bottom_ratio=0.05):
        self.team_order = team_order
        self.width_ratio = width_ratio  # of the frame width
        self.bottom_ratio = bottom_ratio  # gap below the board, of the frame height
        self._key = None
        self._image = None

    def draw(self, frame, percentages, team_colors=None):
        """Draws on `frame` itself. percentages and team_colors are in team order (0, 1)."""
        h, w = frame.shape[:2]
        left, right = self.team_order
        colors = team_colors or (NO_TEAM_COLOR, NO_TEAM_COLOR)
        key = (w, percentages[left], percentages[right], colors[left], colors[right])
        if key != self._key:  # only redrawn when a number changes
            self._key, self._image = key, self._render(*key)
        board = self._image
        bh, bw = board.shape[:2]
        x = (w - bw) // 2
        y = h - bh - int(self.bottom_ratio * h)
        frame[y:y + bh, x:x + bw] = board
        return frame

    def _render(self, frame_width, left, right, left_color, right_color):
        width = int(self.width_ratio * frame_width)
        height = max(int(width * 0.085), 12)
        W, H = width * SCALE, height * SCALE
        image = Image.new("RGB", (W, H), BACKGROUND[::-1])
        draw = ImageDraw.Draw(image)

        strip = max(int(0.012 * W), 1)
        draw.rectangle((0, 0, strip, H), fill=tuple(left_color[::-1]))
        draw.rectangle((W - strip - 1, 0, W, H), fill=tuple(right_color[::-1]))

        white = TEXT_COLOR[::-1]
        numbers, title = load_font(int(0.62 * H)), load_font(int(0.5 * H))
        draw.text((0.13 * W, H / 2), f"{left}%", font=numbers, fill=white, anchor="mm")
        draw.text((0.87 * W, H / 2), f"{right}%", font=numbers, fill=white, anchor="mm")
        self._spaced_text(draw, W / 2, H / 2, "BALL POSSESSION", title, 0.06 * H, white)

        small = np.asarray(image)[:, :, ::-1]
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _spaced_text(draw, x, y, text, font, spacing, fill):
        """Centred text with extra space between the letters."""
        widths = [draw.textlength(c, font=font) for c in text]
        x -= (sum(widths) + spacing * (len(text) - 1)) / 2
        for char, width in zip(text, widths):
            draw.text((x, y), char, font=font, fill=fill, anchor="lm")
            x += width + spacing
