"""Draws simple road pictures, so that the project needs no camera and no download."""

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 360
HORIZON = 200  # the row where the road ends


def draw_road(shift: int = 0, noise: float = 8.0, dash_offset: float = 0.0, seed: int = 0) -> np.ndarray:
    """shift moves the lane sideways: positive means the car is left of the lane centre."""
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[:HORIZON] = (210, 170, 120)  # sky (OpenCV uses blue, green, red)
    image[HORIZON:] = (60, 110, 60)    # grass
    middle = WIDTH // 2
    road = np.array([(middle - 40, HORIZON), (middle + 40, HORIZON), (WIDTH + 60, HEIGHT), (-60, HEIGHT)])
    cv2.fillPoly(image, [road], (75, 75, 75))

    left, right = true_lane(shift)
    draw_line(image, left, dash_offset=None)
    draw_line(image, right, dash_offset=dash_offset)

    random = np.random.default_rng(seed)
    noisy = image + random.normal(0, noise, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def true_lane(shift: int = 0):
    """The real lane lines as (x at the horizon, x at the bottom of the picture)."""
    middle = WIDTH // 2
    return (middle - 20, middle - 220 + shift), (middle + 20, middle + 220 + shift)


def draw_line(image, line, dash_offset):
    x_top, x_bottom = line
    pieces = [(0.02, 1.0)]
    if dash_offset is not None:  # a dashed line; the dashes move as the car drives
        starts = (np.arange(6) + dash_offset % 1.0) / 5 - 0.2
        pieces = [(max(s, 0.02), min(s + 0.11, 1.0)) for s in starts if 0.02 < s + 0.11 and s < 1.0]
    for start, end in pieces:
        corners = []
        for part, side in ((start, -1), (start, 1), (end, 1), (end, -1)):
            x = x_top + (x_bottom - x_top) * part
            y = HORIZON + (HEIGHT - HORIZON) * part
            corners.append((round(x + side * (1 + 6 * part)), round(y)))
        cv2.fillPoly(image, [np.array(corners)], (235, 235, 235))
