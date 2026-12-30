"""
Measures how the broadcast camera moved between two frames (pan, tilt and
zoom), so things tracked in image coordinates can be moved along with it.

Corner points on the pitch (grass texture, lines) are followed from the
previous frame to this one with optical flow. Players are masked out because
they move on their own. A similarity transform (shift, rotation, uniform
zoom) is fitted to the points with RANSAC, which ignores the few that were
followed wrongly.

The result is a 2x3 matrix that maps a point in the previous frame to the
same spot on the pitch in the current frame.
"""

import cv2
import numpy as np

IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)


def apply_affine(matrix, points):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    return points @ matrix[:, :2].T + matrix[:, 2]


class CameraMotion:
    def __init__(self, scale=0.5, max_corners=300, min_inliers=12, player_padding=6):
        # Work on a smaller copy of the frame; camera motion doesn't need full detail.
        self.scale = scale
        self.max_corners = max_corners
        self.min_inliers = min_inliers
        self.player_padding = player_padding
        self.reset()

    def reset(self):
        self.prev_gray = None
        self.prev_mask = None

    def _prepare(self, frame, players, mask):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        h, w = gray.shape
        if mask is None:
            feature_mask = np.full((h, w), 255, np.uint8)
        else:
            feature_mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        pad = self.player_padding
        for det in players or []:
            x1, y1, x2, y2 = (det.box * self.scale).astype(int)
            feature_mask[max(y1 - pad, 0):y2 + pad, max(x1 - pad, 0):x2 + pad] = 0
        return gray, feature_mask

    def update(self, frame, players=None, mask=None):
        """Returns the previous-to-current frame transform (identity on the first frame)."""
        gray, feature_mask = self._prepare(frame, players, mask)
        prev_gray, prev_mask = self.prev_gray, self.prev_mask
        self.prev_gray, self.prev_mask = gray, feature_mask
        if prev_gray is None:
            return IDENTITY.copy()

        corners = cv2.goodFeaturesToTrack(
            prev_gray, self.max_corners, qualityLevel=0.01, minDistance=8, mask=prev_mask
        )
        if corners is None or len(corners) < self.min_inliers:
            return IDENTITY.copy()
        moved, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, corners, None)
        ok = status.ravel() == 1
        if ok.sum() < self.min_inliers:
            return IDENTITY.copy()

        matrix, inliers = cv2.estimateAffinePartial2D(
            corners[ok], moved[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if matrix is None or inliers.sum() < self.min_inliers:
            return IDENTITY.copy()
        matrix = matrix.astype(np.float32)
        # Translation was measured on the shrunk frame; rotation/zoom are scale free.
        matrix[:, 2] /= self.scale
        return matrix
