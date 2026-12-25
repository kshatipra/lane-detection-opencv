import numpy as np
import pytest

from lane_detector import detect_lane, draw_lane, offset_from_centre, x_at
from road import HEIGHT, WIDTH, draw_road, true_lane


@pytest.mark.parametrize("shift", [-60, -30, 0, 30, 60])
@pytest.mark.parametrize("dash_offset", [0.0, 0.3, 0.6])
def test_finds_both_lines_close_to_the_true_position(shift, dash_offset):
    left, right = detect_lane(draw_road(shift, dash_offset=dash_offset))
    true_left, true_right = true_lane(shift)
    assert x_at(left, HEIGHT) == pytest.approx(true_left[1], abs=12)
    assert x_at(right, HEIGHT) == pytest.approx(true_right[1], abs=12)


def test_offset_tells_where_the_lane_centre_is():
    left, right = detect_lane(draw_road(shift=50))
    assert offset_from_centre(left, right, WIDTH, HEIGHT) == pytest.approx(50, abs=10)


def test_finds_nothing_in_an_empty_picture():
    empty = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    assert detect_lane(empty) == (None, None)
    assert draw_lane(empty, None, None).shape == empty.shape
