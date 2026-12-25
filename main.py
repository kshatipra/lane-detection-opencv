"""Finds the lane in a picture: python3 main.py [picture.jpg]. Without a picture it draws one."""

import argparse

import cv2
import numpy as np

from lane_detector import detect_lane, draw_lane, find_edges, keep_road_area
from road import draw_road


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="a road picture; left out: a drawn road")
    parser.add_argument("--output", default="docs/result.png")
    arguments = parser.parse_args()

    image = cv2.imread(arguments.image) if arguments.image else draw_road(shift=40, dash_offset=0.3)
    if image is None:
        raise SystemExit(f"Cannot read {arguments.image}")

    left, right = detect_lane(image)
    print(f"Left line found: {left is not None}, right line found: {right is not None}")

    edges = cv2.cvtColor(keep_road_area(find_edges(image)), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(arguments.output, np.hstack([image, edges, draw_lane(image, left, right)]))
    print(f"Saved {arguments.output}: input, edges, result")


if __name__ == "__main__":
    main()
