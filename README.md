# Road Lane Detection for Self-Driving Cars

A classical computer-vision pipeline that highlights road lane markings in real time. Designed as the perception front-end for a self-driving car's lane-keeping module.

**Inputs:** still images, video files, or a live webcam feed (via desktop GUI or CLI).
**Outputs:** the original frame with the detected left/right lane lines and the driving corridor drawn on top, plus a status HUD that reports **detection state**, **live FPS**, **lane-centre offset in metres**, and a **lane-departure warning** (CENTERED / DRIFTING / LANE DEPARTURE!).
**Performance:** ~50–65 FPS on a CPU for 960×540 dashcam video (well above the 25–30 FPS source rate, i.e. real-time with headroom).

---

## Pipeline

1. **Gaussian Blur** — smooths sensor noise before edge detection.
2. **Canny Edge Detection** — finds gradient discontinuities (potential lane edges).
3. **HSV Colour Filtering** — restricts edges to white and yellow pixels typical of lane paint.
4. **Region-of-Interest Mask** — discards sky, hood, and roadside clutter via a trapezoidal mask.
5. **Probabilistic Hough Transform** — fits line segments to the surviving edges.
6. **Slope-based Classification** — separates segments into left (negative slope) and right (positive slope), within a `[MIN_SLOPE, MAX_SLOPE]` band that rejects near-horizontal noise and near-vertical centre markings.
7. **Bottom-x Filtering** — keeps only segments whose projected intersection with the bottom of the image falls inside an expected band for each side, excluding adjacent-lane markings.
8. **Least-squares Averaging** — collapses surviving segments into one line per side.
9. **Temporal Smoothing** — a rolling 10-frame buffer stabilises detections across video frames.
10. **Vanishing-Point Capping** — the drawn polygon is clipped to never extrapolate past the point where the two lines converge, preventing the corridor from inverting into a bow-tie.
11. **Lane-Centre Offset** — the camera's horizontal offset from the corridor midpoint is computed in metres (using a 3.7 m standard lane width) and surfaced as a **LANE DEPARTURE** warning when it exceeds half the lane width.
12. **Overlay & HUD** — lane lines, translucent corridor polygon, and a two-row HUD with detection status, live FPS, lane-centre offset, and departure warning.

---

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.8+.

---

## Usage

### Desktop GUI (recommended)

Just run with no arguments to open the GUI:

```bash
python lane_detection.py
```

You get **Open Image**, **Open Video**, and **Start Webcam** buttons, a **Stop** button, a **Debug pipeline view** toggle, and a live embedded preview. Closes cleanly with the window's close button.

### Command-line

```bash
# Single image
python lane_detection.py test_road.jpg

# Video file
python lane_detection.py test_videos_real/solidWhiteRight.mp4

# Live webcam
python lane_detection.py webcam

# Show the 4-panel diagnostic pipeline view
python lane_detection.py test_road.jpg --debug

# Disable writing the annotated output file
python lane_detection.py drive.mp4 --no-save

# Force-launch the GUI even with other args
python lane_detection.py --gui
```

Keyboard controls during a CLI video/webcam session:
- `Q` — quit
- `D` — toggle the debug pipeline view

Run `python lane_detection.py --help` for full CLI documentation.

---

## Generating a synthetic test image

```bash
python make_test_image.py
```

Produces `test_road.jpg`, a 960×540 dashcam-style scene with two solid white outer lanes and a dashed yellow centre line.

---

## Files

| File                          | Purpose                                                          |
| ----------------------------- | ---------------------------------------------------------------- |
| `lane_detection.py`           | Main detection pipeline and CLI                                  |
| `make_test_image.py`          | Generates the synthetic test image                               |
| `test_road.jpg`               | Synthetic input image                                            |
| `test_road_lanes.jpg`         | Synthetic annotated output                                       |
| `test_road_debug.jpg`         | Synthetic 4-panel pipeline view                                  |
| `test_images_real/`           | Real-world dashcam frames (Udacity CarND-LaneLines public set)   |
| `test_images_real/output/`    | Annotated + debug outputs for each real frame                    |
| `test_videos_real/`           | Real-world dashcam videos (Udacity CarND-LaneLines public set)   |
| `test_videos_real/*_lanes.mp4`| Annotated output videos                                          |
| `requirements.txt`            | Python dependencies                                              |

### Running the real-image batch

```bash
python -c "
import cv2, os, glob; from lane_detection import process_frame
os.makedirs('test_images_real/output', exist_ok=True)
for p in sorted(glob.glob('test_images_real/*.jpg')):
    cv2.imwrite(f'test_images_real/output/{os.path.basename(p)}', process_frame(cv2.imread(p)))
"
```

---

## Tuning

All thresholds live at the top of `lane_detection.py` under the **Tunable parameters** section. The most useful knobs:

- `CANNY_LOW` / `CANNY_HIGH` — edge-detection sensitivity.
- `HOUGH_THRESHOLD`, `HOUGH_MIN_LEN`, `HOUGH_MAX_GAP` — line-segment strictness.
- `WHITE_*`, `YELLOW_*` — HSV bounds for lane-paint colours.
- `ROI_TOP_RATIO` — how far up the frame the road trapezoid extends.
- `SMOOTHING_FRAMES` — temporal-smoothing window length.
- `MIN_SLOPE` / `MAX_SLOPE` — slope band kept after Hough; discards near-horizontal noise and near-vertical centre markings.
- `LEFT_BOTTOM_X_RANGE` / `RIGHT_BOTTOM_X_RANGE` — accepted horizontal-position bands (as a fraction of width) where each lane line is allowed to meet the bottom of the image; filters out adjacent-lane markings.
- `VP_CAP_BUFFER` — pixels below the vanishing point at which the drawn driving-corridor polygon is clipped, so it never extrapolates past the convergence point and inverts into a bow-tie shape.
- `LANE_WIDTH_M` — assumed real-world lane width (default 3.7 m) used to convert pixel offset → metres.
- `DRIFT_RATIO` / `DEPARTURE_RATIO` — `|offset| / (corridor/2)` thresholds above which the HUD shows `DRIFTING` and `LANE DEPARTURE!` respectively.
