"""
Works out which team everyone on the pitch plays for, from HSV shirt colours.

Nothing about the kits has to be set up. For every person:
  1. The upper body is cut out and pixels in this pitch's own shade of green
     are removed. Only that shade, so a green shirt is still visible.
  2. What is left becomes a small colour histogram: hue for colourful pixels,
     brightness (black / grey / white) for the rest.

Teams: the shirts from the first few seconds are split into two groups. From
then on a player belongs to the team whose shirt theirs looks most like.

Referee: never gets a team. Someone is a referee if the player detector says
so, or if their shirt looks more like the referee's than like either team's.

Goalkeepers: their shirt matches neither team, so position decides. A keeper
stands at one end of the players, and the team that is closer to that end on
average is defending it. That is wrong in some frames (corners, for example),
so every sighting is one vote, and the votes are kept per goalkeeper shirt
colour. Shirt colours stay the same when the teams change ends at half-time,
so the votes stay correct too.

update() fills in Detection.team: 0 or 1, or None for referees and anyone it
can't place. Only people with a team should count towards possession. It also
fixes Detection.cls when the shirt shows that the detector mixed up player,
goalkeeper and referee.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

HUE_BINS = 12
GRAY_BINS = 4


def pitch_color_range(frame, grass):
    """The HSV range of this pitch's grass, from a mask of grass pixels."""
    pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[grass > 0][::50]
    if len(pixels) < 50:
        return None
    low, high = np.percentile(pixels, [2, 98], axis=0)
    return (
        np.array([low[0] - 3, low[1] - 15, low[2] - 40]),
        np.array([high[0] + 3, 255, 255]),
    )


def shirt_pixels(frame, box, pitch_range=None):
    """HSV pixels of the upper body without grass, or None if too few are visible."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    top, bottom = max(int(y1 + 0.15 * h), 0), max(int(y1 + 0.5 * h), 0)
    left, right = max(int(x1 + 0.2 * w), 0), max(int(np.ceil(x2 - 0.2 * w)), 0)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    total = len(pixels)
    if pitch_range is not None:
        low, high = pitch_range
        pixels = pixels[~((pixels >= low) & (pixels <= high)).all(axis=1)]
    return pixels if len(pixels) >= max(12, 0.15 * total) else None


def shirt_histogram(pixels):
    """Colour histogram; the straight-line distance between two runs from 0 (same) to 1.41."""
    hue, sat, val = pixels.T
    # Hue means nothing in dark or washed-out pixels, so those count as black/grey/white.
    colorful = np.clip((sat - 40) / 50, 0, 1) * np.clip((val - 40) / 50, 0, 1)
    hist = np.zeros(HUE_BINS + GRAY_BINS, np.float32)

    # Each pixel is shared between its two nearest bins, so small shifts change little.
    pos = hue / (180 / HUE_BINS) - 0.5
    low = np.floor(pos).astype(int)
    share = pos - low
    np.add.at(hist, low % HUE_BINS, colorful * (1 - share))
    np.add.at(hist, (low + 1) % HUE_BINS, colorful * share)

    pos = np.clip(val / (256 / GRAY_BINS) - 0.5, 0, GRAY_BINS - 1 - 1e-4)
    low = pos.astype(int)
    share = pos - low
    np.add.at(hist, HUE_BINS + low, (1 - colorful) * (1 - share))
    np.add.at(hist, HUE_BINS + low + 1, (1 - colorful) * share)
    return np.sqrt(hist / hist.sum())


def distance(a, b):
    return float(np.linalg.norm(a - b))


@dataclass
class Kit:
    """Running average of one shirt."""
    hist: np.ndarray
    count: int = 1
    votes: list = field(default_factory=lambda: [0, 0])  # goalkeepers only: per team

    def add(self, hist, max_count=200):
        self.count += 1
        self.hist = self.hist + (hist - self.hist) / min(self.count, max_count)

    @property
    def lead(self):
        return self.votes[0] - self.votes[1]


class TeamClassifier:
    def __init__(
        self,
        fit_shirts=300,
        fit_every=3,
        max_distance=0.85,
        same_team_distance=0.6,
        same_keeper_distance=0.85,
        keeper_margin=0.15,
        min_sightings=15,
        min_side_players=6,
        keeper_end_share=0.8,
    ):
        # Shirts needed to learn the teams, collected from every Nth frame.
        self.fit_shirts = fit_shirts
        self.fit_every = fit_every
        # Shirts further than this from everything known get no team.
        self.max_distance = max_distance
        # A detected goalkeeper whose shirt is this close to a team's is really a player.
        self.same_team_distance = same_team_distance
        # Goalkeeper shirts closer than this are the same shirt. Loose, because only two
        # exist and they look quite different in sun, shade and against the net.
        self.same_keeper_distance = same_keeper_distance
        # A detected player is only called a goalkeeper if the shirt fits better by this much.
        self.keeper_margin = keeper_margin
        # A referee or goalkeeper shirt is only trusted after being seen this often.
        self.min_sightings = min_sightings
        # A goalkeeper vote needs this many players of each team in the picture, and
        # the keeper beyond this share of them.
        self.min_side_players = min_side_players
        self.keeper_end_share = keeper_end_share
        self.reset()

    def reset(self):
        """Forget the kits. Only for a new match; cuts and replays don't change shirts."""
        self.samples = []
        self.frames = 0
        self.teams = None  # two Kits once learned
        self.team_colors = None  # typical shirt colour of each team, BGR
        self.referee = None
        self.keepers = []

    @property
    def ready(self):
        return self.teams is not None

    def update(self, frame, detections, grass):
        """Sets .team (and corrects .cls) on every detection. grass: mask of grass on the pitch."""
        pitch_range = pitch_color_range(frame, grass)
        pixels = [shirt_pixels(frame, d.box, pitch_range) for d in detections]
        self.classify(detections, pixels)

    def classify(self, detections, pixels):
        hists = [None if p is None else shirt_histogram(p) for p in pixels]
        for det, hist in zip(detections, hists):
            det.team = None
            if det.cls == "referee" and hist is not None:
                if self.referee is None:
                    self.referee = Kit(hist)
                else:
                    self.referee.add(hist)

        if not self.ready:
            self._collect(detections, pixels, hists)
            if not self.ready:
                return

        keepers = []
        for det, hist in zip(detections, hists):
            if hist is None or det.cls == "referee":
                continue
            dists = [distance(hist, team.hist) for team in self.teams]
            team = int(np.argmin(dists))
            best = dists[team]
            if self._trusted(self.referee) and distance(hist, self.referee.hist) < best:
                if det.cls == "player":
                    det.cls = "referee"
                    continue
            if det.cls == "goalkeeper":
                if best < self.same_team_distance:
                    det.cls, det.team = "player", team
                else:
                    keepers.append((det, self._keeper_kit(hist)))
                continue
            kit = self._nearest(hist, self._main_keepers())
            if kit is not None and distance(hist, kit.hist) < min(
                best - self.keeper_margin, self.same_team_distance
            ):
                det.cls = "goalkeeper"
                keepers.append((det, kit))
            elif best <= self.max_distance:
                det.team = team

        for det, kit in keepers:
            side = self._defending_team(det, detections)
            if side is not None:
                kit.votes[side] += 1
        for det, kit in keepers:
            det.team = self._keeper_team(kit)

    def _trusted(self, kit):
        return kit is not None and kit.count >= self.min_sightings

    def _collect(self, detections, pixels, hists):
        self.frames += 1
        if (self.frames - 1) % self.fit_every:
            return
        self.samples += [
            (hist, np.median(p, axis=0))
            for det, p, hist in zip(detections, pixels, hists)
            if det.cls == "player" and hist is not None
        ]
        if len(self.samples) >= self.fit_shirts:
            self._fit()

    def _fit(self):
        hists = np.array([hist for hist, _ in self.samples], np.float32)
        medians = np.array([median for _, median in self.samples])
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        _, labels, centers = cv2.kmeans(hists, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        if np.bincount(labels, minlength=2).min() < 0.2 * len(labels):
            # One group is just a few odd shirts, not a team. Try again with newer frames.
            self.samples = self.samples[len(self.samples) // 2:]
            return

        self.teams, self.team_colors = [], []
        for team in (0, 1):
            member = labels == team
            dists = np.linalg.norm(hists - centers[team], axis=1)
            # Leave out the worst fifth: overlapping players, blur, a mislabelled referee.
            typical = member & (dists <= np.quantile(dists[member], 0.8))
            self.teams.append(Kit(hists[typical].mean(axis=0), int(typical.sum())))
            # Average through BGR, because the hue of red wraps around from 179 to 0.
            hsv = medians[typical].astype(np.uint8).reshape(-1, 1, 3)
            bgr = np.median(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(-1, 3), axis=0)
            self.team_colors.append(tuple(int(c) for c in bgr))
        self.samples = []

    def _nearest(self, hist, kits):
        return min(kits, key=lambda kit: distance(hist, kit.hist), default=None)

    def _main_keepers(self):
        """The two goalkeeper shirts seen most; anything else is a stray detection."""
        trusted = [kit for kit in self.keepers if self._trusted(kit)]
        return sorted(trusted, key=lambda kit: -kit.count)[:2]

    def _keeper_kit(self, hist):
        kit = self._nearest(hist, self.keepers)
        if kit is not None and distance(hist, kit.hist) < self.same_keeper_distance:
            kit.add(hist)
        else:
            kit = Kit(hist)
            self.keepers.append(kit)
        return kit

    def _defending_team(self, keeper, detections):
        """The team that is, on average, closer to the keeper's end. None if unclear."""
        xs = [
            np.array([d.feet[0] for d in detections if d.cls == "player" and d.team == team])
            for team in (0, 1)
        ]
        if min(len(x) for x in xs) < self.min_side_players:
            return None
        share_left = float((np.concatenate(xs) < keeper.feet[0]).mean())
        if share_left >= self.keeper_end_share:
            return int(xs[1].mean() > xs[0].mean())
        if share_left <= 1 - self.keeper_end_share:
            return int(xs[1].mean() < xs[0].mean())
        return None

    def _keeper_team(self, kit):
        lead = kit.lead
        # The two keepers play for different teams, so evidence about one is evidence about both.
        main = self._main_keepers()
        if len(main) == 2 and any(kit is k for k in main):
            other = main[0] if kit is main[1] else main[1]
            lead -= other.lead
        if lead == 0:
            return None
        return 0 if lead > 0 else 1
