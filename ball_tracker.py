"""
Follows the ball from frame to frame.

A Kalman filter keeps a smoothed position and velocity for the ball:
  1. The estimate is first moved along with the camera (see camera_motion.py).
  2. It predicts where the ball should be now.
  3. The detector looks in a 640x640 window around that prediction.
  4. Of the candidates within a gate around the prediction, the one with the
     best mix of confidence and closeness is accepted and corrects the filter.
  5. If nothing is accepted, the filter coasts on its prediction for a few
     frames (passes behind players, motion blur). After too many misses the
     ball is lost and the whole frame is searched again.

The tracker must be reset whenever the shot changes (invalid frame, replay,
cut), because positions from a different shot mean nothing.

Statuses:
    detected    the ball was found this frame
    predicted   not found this frame, position is the filter's guess
    lost        no idea where the ball is
"""

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from camera_motion import apply_affine


@dataclass
class BallState:
    pos: tuple | None  # x, y in the current frame
    vel: tuple | None  # pixels per frame
    status: str
    conf: float = 0.0
    candidates: list = field(default_factory=list)


class BallTracker:
    def __init__(
        self,
        detector,
        init_conf=0.35,
        max_coast=10,
        gate=50.0,
        gate_growth=15.0,
        gate_speed_factor=0.5,
        dist_weight=0.5,
        process_noise=4.0,
        measurement_noise=2.0,
        trail_length=25,
    ):
        self.detector = detector
        # Starting a new track needs a more confident hit than continuing one.
        self.init_conf = init_conf
        self.max_coast = max_coast
        self.gate = gate
        self.gate_growth = gate_growth
        self.gate_speed_factor = gate_speed_factor
        self.dist_weight = dist_weight
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.trail = deque(maxlen=trail_length)
        self.reset()

    def reset(self):
        self.kf = None
        self.misses = 0
        self.trail.clear()
        self.state = BallState(None, None, "lost")

    def _new_filter(self, x, y):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        q = self.process_noise
        kf.processNoiseCov = np.diag([q / 4, q / 4, q, q]).astype(np.float32)
        r = self.measurement_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * r
        kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
        kf.errorCovPost = np.diag([r, r, 400, 400]).astype(np.float32)
        return kf

    def _follow_camera(self, motion):
        if self.kf is not None:
            s = self.kf.statePost
            s[:2, 0] = apply_affine(motion, s[:2, 0])[0]
            s[2:, 0] = motion[:, :2] @ s[2:, 0]
            self.kf.statePost = s
        if self.trail:
            moved = apply_affine(motion, list(self.trail))
            self.trail.clear()
            self.trail.extend(map(tuple, moved))

    def update(self, frame, players=None, mask=None, motion=None):
        if motion is not None:
            self._follow_camera(motion)
        if self.kf is None:
            self.state = self._acquire(frame, players, mask)
        else:
            self.state = self._track(frame, players, mask)

        if self.state.pos is not None:
            self.trail.append(self.state.pos)
        elif self.trail:
            self.trail.popleft()
        return self.state

    def _acquire(self, frame, players, mask):
        candidates = self.detector.detect_full(frame, players, mask)
        confident = [c for c in candidates if c.conf >= self.init_conf]
        if not confident:
            return BallState(None, None, "lost", candidates=candidates)
        best = max(confident, key=lambda c: c.conf)
        self.kf = self._new_filter(*best.center)
        self.misses = 0
        return BallState(best.center, (0.0, 0.0), "detected", best.conf, candidates)

    def _track(self, frame, players, mask):
        pred = self.kf.predict().ravel()
        px, py, vx, vy = map(float, pred)
        candidates = self.detector.detect_window(frame, (px, py), players, mask)

        gate = (
            self.gate
            + self.gate_growth * self.misses
            + self.gate_speed_factor * float(np.hypot(vx, vy))
        )
        best, best_score = None, -np.inf
        for cand in candidates:
            dist = float(np.hypot(cand.center[0] - px, cand.center[1] - py))
            if dist > gate:
                continue
            score = cand.conf - self.dist_weight * dist / gate
            if score > best_score:
                best, best_score = cand, score

        if best is not None:
            post = self.kf.correct(np.array([[best.center[0]], [best.center[1]]], np.float32)).ravel()
            self.misses = 0
            return BallState(
                (float(post[0]), float(post[1])), (float(post[2]), float(post[3])),
                "detected", best.conf, candidates,
            )

        self.misses += 1
        # Without a correction OpenCV leaves statePost stale; carry the prediction forward.
        self.kf.statePost = self.kf.statePre.copy()
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        if self.misses > self.max_coast:
            self.kf = None
            return BallState(None, None, "lost", candidates=candidates)
        h, w = frame.shape[:2]
        if not (0 <= px < w and 0 <= py < h):
            self.kf = None
            return BallState(None, None, "lost", candidates=candidates)
        return BallState((px, py), (vx, vy), "predicted", 0.0, candidates)
