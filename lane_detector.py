"""Finds the left and right lane line in a road picture with classic OpenCV steps."""

import cv2
import numpy as np


def find_edges(image: np.ndarray) -> np.ndarray:
    """Grey picture, a little blur against noise, then Canny finds strong changes."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grey, (5, 5), 0)
    return cv2.Canny(blurred, 80, 160)


def keep_road_area(edges: np.ndarray) -> np.ndarray:
    """Blacks out everything outside a trapezoid in front of the car."""
    height, width = edges.shape
    corners = np.array([
        (int(width * 0.05), height), (int(width * 0.42), int(height * 0.62)),
        (int(width * 0.58), int(height * 0.62)), (int(width * 0.95), height),
    ])
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, [corners], 255)
    return cv2.bitwise_and(edges, mask)


def detect_lane(image: np.ndarray):
    """Returns the left and right line as (slope, offset) in x = slope * y + offset.

    A line is None when it was not found.
    """
    edges = keep_road_area(find_edges(image))
    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=15, maxLineGap=20)
    left, right = [], []
    for x1, y1, x2, y2 in segments.reshape(-1, 4) if segments is not None else []:
        if abs(int(y2) - int(y1)) < 5:
            continue  # nearly horizontal, so it cannot be a lane line
        slope = (x2 - x1) / (y2 - y1)
        # Going down the picture, the left line runs to the left and the right line to the right.
        side = left if slope < 0 else right
        side += [(x1, y1), (x2, y2)]
    return fit_line(left), fit_line(right)


def fit_line(points):
    """Fits one straight line through all points of one side."""
    if len(points) < 4:
        return None
    x, y = np.array(points, dtype=float).T
    slope, offset = np.polyfit(y, x, 1)  # x from y, because lane lines are nearly vertical
    return slope, offset


def x_at(line, y: float) -> float:
    slope, offset = line
    return slope * y + offset


def offset_from_centre(left, right, width: int, height: int) -> float:
    """How far the lane centre is from the picture centre, in pixels, at the bottom."""
    return (x_at(left, height) + x_at(right, height)) / 2 - width / 2


def draw_lane(image: np.ndarray, left, right) -> np.ndarray:
    result = image.copy()
    height, width = image.shape[:2]
    if left is None or right is None:
        cv2.putText(result, "lane not found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return result
    top = int(height * 0.62)
    corners = np.array([(x_at(left, height), height), (x_at(left, top), top),
                        (x_at(right, top), top), (x_at(right, height), height)], dtype=np.int32)
    overlay = image.copy()
    cv2.fillPoly(overlay, [corners], (80, 200, 80))
    result = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)
    offset = offset_from_centre(left, right, width, height)
    cv2.putText(result, f"lane centre: {offset:+.0f} px", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return result
