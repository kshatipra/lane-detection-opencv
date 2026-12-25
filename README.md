# Lane detection with OpenCV

Finds the left and right lane line in a road picture and measures how far the car is from the middle of the lane. It uses classic image processing, no neural network.

![Input, edges and result](docs/result.png)

## Run it

```
pip install -r requirements.txt
python3 main.py              # draws a road and finds the lane
python3 main.py photo.jpg    # uses your own picture
```

## Steps

1. Make the picture grey and blur it a little, so noise isn't mistaken for an edge.
2. Find edges with Canny.
3. Keep only the area in front of the car.
4. Find straight pieces with the Hough transform.
5. Pieces leaning one way belong to the left line, the others to the right line. Fit one line through each group.

One detail in the code: the lines are fitted as x from y, not y from x. Lane lines are close to vertical, and a vertical line has no slope in the usual form.

## How well does it work?

The road is drawn by `road.py`, so the true position of the lines is known. The tests check 15 roads with solid and dashed lines, and both lines have to be within 12 pixels (the picture is 640 wide). Run them with `pytest`.

It has only been tested on drawn roads. Real photos have shadows, curves and other cars, and the camera sits at a different height, so expect to adjust the area in `keep_road_area` and the Canny limits. Curves won't work, since it only fits straight lines.
