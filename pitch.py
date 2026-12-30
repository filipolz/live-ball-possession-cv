"""
Finds the grass and the outline of the pitch in a frame.

The grass mask is every green pixel. The pitch mask fills in that grass area
(so players and white lines standing on it count as pitch too) and keeps only
the biggest green region, which is the field itself. It's used to throw away
detections of people who are not standing on the pitch, like fans and
camera operators.
"""

import cv2
import numpy as np


def grass_mask(frame, hue_range=(30, 80), sat_min=40, val_min=40):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([hue_range[0], sat_min, val_min])
    upper = np.array([hue_range[1], 255, 255])
    return cv2.inRange(hsv, lower, upper)


def pitch_mask(frame, grass=None):
    if grass is None:
        grass = grass_mask(frame)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    closed = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(grass)
    if contours:
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        cv2.fillPoly(mask, [hull], 255)
    return mask


def line_mask(frame, pitch):
    """Bright, unsaturated pixels on the pitch: the painted lines."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 60, 255]))
    return cv2.bitwise_and(white, pitch)


def distance_to_pitch_edge(mask):
    """Pixel distance from each point to the nearest non-pitch pixel.

    The frame border does not count as an edge, so a player at the bottom of
    the frame is not treated as being at the edge of the pitch.
    """
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5)
