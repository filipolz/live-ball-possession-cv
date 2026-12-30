"""
Decides which team has possession and adds up each team's time.

On every valid frame:
  1. The player closest to the ball is found. Only people with a team count,
     and only within a set distance of the ball. That distance is measured in
     player heights, so it means the same at any zoom.
  2. Once the same team has been closest for `frames_to_win` frames in a row,
     it gets possession.
  3. It keeps possession, also while a pass is on its way, until the other
     team manages the same.
  4. The frame is added to the time of the team in possession.

Frames where nobody is close to the ball (a pass) or the ball is lost only
pause the count, because the same team usually still has it. After `max_gap`
of those in a row too much could have happened, so the count starts again.

Invalid frames (replays, close-ups) must not be passed in at all. That pauses
everything: the count, the gap and the clock.
"""

import numpy as np


def ball_distance(ball, box):
    """Distance from the ball to a player's feet, in heights of that player."""
    x1, y1, x2, y2 = box
    dx = max(x1 - ball[0], 0, ball[0] - x2)
    # Anywhere from the knees down is at the feet; a ball above that is further away.
    knees = y2 - 0.25 * (y2 - y1)
    dy = max(knees - ball[1], 0, ball[1] - y2)
    return float(np.hypot(dx, dy) / max(y2 - y1, 1))


class PossessionTracker:
    def __init__(self, frames_to_win=25, max_distance=1.0, max_gap=25):
        # 40 frames missed whole spells on real footage; 20 or fewer gave the ball
        # away when it only rolled past an opponent. See tools/eval_possession.py.
        self.frames_to_win = frames_to_win
        self.max_distance = max_distance
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        """Back to 0-0. Only for a new match."""
        self.team = None  # team in possession, 0 or 1
        self.frames = [0, 0]  # valid frames each team has had possession
        self.closest = None  # the Detection closest to the ball this frame
        self.streak_team = None
        self.streak = 0
        self.gap = 0

    def update(self, ball_pos, detections):
        """Call once per valid frame. ball_pos is None when the ball is lost."""
        self.closest = self._closest(ball_pos, detections)
        if self.closest is None:
            self.gap += 1
            if self.gap > self.max_gap:
                self.streak_team, self.streak = None, 0
        else:
            self.gap = 0
            if self.closest.team != self.streak_team:
                self.streak_team, self.streak = self.closest.team, 0
            self.streak += 1
            if self.streak >= self.frames_to_win:
                self.team = self.streak_team

        if self.team is not None:
            self.frames[self.team] += 1
        return self.team

    def _closest(self, ball_pos, detections):
        if ball_pos is None:
            return None
        near = [(ball_distance(ball_pos, d.box), d) for d in detections if d.team is not None]
        dist, det = min(near, key=lambda pair: pair[0], default=(np.inf, None))
        return det if dist <= self.max_distance else None

    @property
    def percentages(self):
        """Whole percentages that always add up to 100, or (0, 0) before anyone has had the ball."""
        total = sum(self.frames)
        if total == 0:
            return 0, 0
        first = int(100 * self.frames[0] / total + 0.5)
        return first, 100 - first
