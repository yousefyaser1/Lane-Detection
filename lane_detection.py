"""Road lane detection: Canny edges + HSV colour filtering + probabilistic Hough transform."""

import argparse
import os
import sys
import time
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np


# ── Tunable parameters ───────────────────────────────────────────────
CANNY_LOW, CANNY_HIGH = 50, 150
BLUR_KERNEL           = 5
HOUGH_RHO             = 2
HOUGH_THETA           = np.pi / 180
HOUGH_THRESHOLD       = 35
HOUGH_MIN_LEN         = 25
HOUGH_MAX_GAP         = 150
LANE_THICKNESS        = 12
LANE_COLOR            = (0, 255, 0)
LANE_FILL_COLOR       = (0, 180, 0)
OVERLAY_ALPHA         = 0.55
SMOOTHING_FRAMES      = 10
MIN_SLOPE             = 0.4
MAX_SLOPE             = 5.0
ROI_TOP_RATIO         = 0.58
LEFT_BOTTOM_X_RANGE   = (0.10, 0.55)   # fraction of image width
RIGHT_BOTTOM_X_RANGE  = (0.45, 0.95)
VP_CAP_BUFFER         = 10             # px below vanishing point to clip the drawn polygon
LANE_WIDTH_M          = 3.7            # US/EU standard lane width — used to convert offset px → metres
DRIFT_RATIO           = 0.25           # |offset| / (corridor/2) above this triggers DRIFT warning
DEPARTURE_RATIO       = 0.50           # above this triggers LANE DEPARTURE warning

WHITE_LOW   = np.array([0, 0, 180])
WHITE_HIGH  = np.array([180, 40, 255])
YELLOW_LOW  = np.array([15, 80, 100])
YELLOW_HIGH = np.array([35, 255, 255])


Line = Tuple[float, float]  # (slope, intercept) in image coords


# ── Temporal smoothing ───────────────────────────────────────────────

class LaneTracker:
    """Rolling-average buffer that stabilises detected lines across video frames."""

    def __init__(self, history: int = SMOOTHING_FRAMES):
        self.left:  deque = deque(maxlen=history)
        self.right: deque = deque(maxlen=history)

    def update(self, left: Optional[Line], right: Optional[Line]) -> Tuple[Optional[Line], Optional[Line]]:
        if left is not None:
            self.left.append(left)
        if right is not None:
            self.right.append(right)
        return self._mean(self.left), self._mean(self.right)

    @staticmethod
    def _mean(history: deque) -> Optional[Line]:
        if not history:
            return None
        arr = np.asarray(history)
        return float(arr[:, 0].mean()), float(arr[:, 1].mean())


# ── Image filtering ──────────────────────────────────────────────────

def color_mask(frame: np.ndarray) -> np.ndarray:
    """Binary mask of HSV ranges typical of white and yellow lane paint."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.bitwise_or(
        cv2.inRange(hsv, WHITE_LOW,  WHITE_HIGH),
        cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH),
    )


def edge_map(frame: np.ndarray) -> np.ndarray:
    """Canny edges restricted to lane-coloured pixels; falls back to plain Canny in low light."""
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    canny   = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    band    = cv2.dilate(color_mask(frame), np.ones((7, 7), np.uint8))
    fused   = cv2.bitwise_and(canny, band)
    return fused if cv2.countNonZero(fused) > 60 else canny


def region_of_interest(image: np.ndarray) -> np.ndarray:
    """Keep only the trapezoidal road area directly in front of the camera."""
    h, w = image.shape[:2]
    mask = np.zeros_like(image)
    vertices = np.array([[
        (int(w * 0.05), h),
        (int(w * 0.42), int(h * ROI_TOP_RATIO)),
        (int(w * 0.58), int(h * ROI_TOP_RATIO)),
        (int(w * 0.95), h),
    ]], dtype=np.int32)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(image, mask)


def hough_lines(edges: np.ndarray) -> Optional[np.ndarray]:
    """Probabilistic Hough transform tuned for lane-length segments."""
    return cv2.HoughLinesP(
        edges,
        rho=HOUGH_RHO, theta=HOUGH_THETA,
        threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LEN,
        maxLineGap=HOUGH_MAX_GAP,
    )


def split_left_right(
    lines: Optional[np.ndarray], h: int, w: int,
) -> Tuple[Optional[Line], Optional[Line]]:
    """Group segments by slope sign + bottom-x position, average each side into one line."""
    if lines is None:
        return None, None
    left_fits, right_fits = [], []
    lx_min, lx_max = LEFT_BOTTOM_X_RANGE[0]  * w, LEFT_BOTTOM_X_RANGE[1]  * w
    rx_min, rx_max = RIGHT_BOTTOM_X_RANGE[0] * w, RIGHT_BOTTOM_X_RANGE[1] * w
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if not (MIN_SLOPE <= abs(slope) <= MAX_SLOPE):
            continue
        intercept  = y1 - slope * x1
        bottom_x   = (h - intercept) / slope
        if slope < 0 and lx_min <= bottom_x <= lx_max:
            left_fits.append((slope, intercept))
        elif slope > 0 and rx_min <= bottom_x <= rx_max:
            right_fits.append((slope, intercept))
    return _average(left_fits), _average(right_fits)


def _average(fits) -> Optional[Line]:
    if not fits:
        return None
    arr = np.asarray(fits)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def line_endpoints(
    line: Optional[Line], y_bot: int, y_top: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Project (slope, intercept) into pixel endpoints at the given top and bottom y."""
    if line is None:
        return None
    slope, intercept = line
    if abs(slope) < 1e-3:
        return None
    x1 = int((y_bot - intercept) / slope)
    x2 = int((y_top - intercept) / slope)
    return x1, y_bot, x2, y_top


def line_intersection(left: Optional[Line], right: Optional[Line]) -> Optional[Tuple[float, float]]:
    """Pixel coords where the two fitted lines meet — i.e. the vanishing point."""
    if left is None or right is None:
        return None
    ml, bl = left
    mr, br = right
    if abs(mr - ml) < 1e-6:
        return None
    x = (bl - br) / (mr - ml)
    y = ml * x + bl
    return x, y


# ── Drawing ──────────────────────────────────────────────────────────

def lane_offset_metres(lp, rp, image_width: int) -> Optional[float]:
    """Signed offset from lane centre at the bottom of the frame; +ve = camera right of centre."""
    if not (lp and rp):
        return None
    lane_centre_px = (lp[0] + rp[0]) / 2.0
    offset_px      = image_width / 2.0 - lane_centre_px
    corridor_px    = max(rp[0] - lp[0], 1)
    return (offset_px / corridor_px) * LANE_WIDTH_M


def draw_overlay(
    frame: np.ndarray,
    left:  Optional[Line],
    right: Optional[Line],
    fps:   Optional[float] = None,
) -> np.ndarray:
    """Lane lines + corridor polygon + HUD with offset and departure warning; clipped at the VP."""
    h, w = frame.shape[:2]
    overlay = np.zeros_like(frame)

    y_bot = h
    y_top = int(h * ROI_TOP_RATIO)
    vp = line_intersection(left, right)
    if vp is not None:
        # Never extrapolate past the vanishing point or the polygon inverts into a bow-tie.
        y_top = max(y_top, int(vp[1]) + VP_CAP_BUFFER)

    lp = line_endpoints(left,  y_bot, y_top)
    rp = line_endpoints(right, y_bot, y_top)
    offset_m = lane_offset_metres(lp, rp, w)

    if lp and rp:
        poly = np.array([[(lp[0], lp[1]), (lp[2], lp[3]),
                          (rp[2], rp[3]), (rp[0], rp[1])]], np.int32)
        cv2.fillPoly(overlay, poly, LANE_FILL_COLOR)

    for pts in (lp, rp):
        if pts:
            cv2.line(overlay, (pts[0], pts[1]), (pts[2], pts[3]),
                     LANE_COLOR, LANE_THICKNESS)

    blended = cv2.addWeighted(frame, 1.0, overlay, OVERLAY_ALPHA, 0)
    _draw_hud(blended, lp is not None, rp is not None, fps, offset_m)
    return blended


def _draw_hud(
    frame: np.ndarray, left_ok: bool, right_ok: bool,
    fps: Optional[float], offset_m: Optional[float],
) -> None:
    """Two-row status bar: detection state + FPS on top, lane offset + departure warning below."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 78), (0, 0, 0), -1)

    status_color = (180, 255, 180) if (left_ok and right_ok) else (60, 180, 255)
    cv2.putText(frame, f"LEFT: {'OK' if left_ok else '--'}    RIGHT: {'OK' if right_ok else '--'}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
    if fps is not None:
        cv2.putText(frame, f"FPS: {fps:5.1f}", (w - 160, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    if offset_m is None:
        cv2.putText(frame, "OFFSET: --", (12, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 150, 150), 2)
        return

    ratio = abs(offset_m) / (LANE_WIDTH_M / 2.0)
    if   ratio > DEPARTURE_RATIO: color, warn = (50, 50, 255),  "LANE DEPARTURE!"
    elif ratio > DRIFT_RATIO:     color, warn = (0, 200, 255),  "DRIFTING"
    else:                         color, warn = (180, 255, 180), "CENTERED"
    side = "R" if offset_m > 0 else "L"
    cv2.putText(frame, f"OFFSET: {abs(offset_m):.2f} m {side}", (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    cv2.putText(frame, warn, (w - 280, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)


# ── Full pipeline ────────────────────────────────────────────────────

def process_frame(
    frame:   np.ndarray,
    tracker: Optional[LaneTracker] = None,
    fps:     Optional[float] = None,
    return_stages: bool = False,
):
    """Edges → ROI → Hough → smoothing → overlay. Returns the annotated frame."""
    h, w = frame.shape[:2]
    edges  = edge_map(frame)
    masked = region_of_interest(edges)
    left, right = split_left_right(hough_lines(masked), h, w)
    if tracker is not None:
        left, right = tracker.update(left, right)
    overlay = draw_overlay(frame, left, right, fps)
    if return_stages:
        return overlay, edges, masked
    return overlay


def debug_grid(frame: np.ndarray, edges: np.ndarray,
               masked: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    """2x2 diagnostic view: raw frame, edge map, ROI mask, final overlay."""
    h, w = frame.shape[:2]

    def tile(img: np.ndarray, label: str) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        small = cv2.resize(img, (w // 2, h // 2))
        cv2.putText(small, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
        return small

    top = np.hstack([tile(frame,  "1) Frame"),    tile(edges,   "2) Edges (Canny+HSV)")])
    bot = np.hstack([tile(masked, "3) ROI Mask"), tile(overlay, "4) Detected Lanes")])
    return np.vstack([top, bot])


# ── Runners ──────────────────────────────────────────────────────────

def run_image(path: str, debug: bool, save: bool) -> None:
    frame = cv2.imread(path)
    if frame is None:
        print(f"[ERROR] Cannot open image: {path}", file=sys.stderr)
        sys.exit(1)
    overlay, edges, masked = process_frame(frame, return_stages=True)
    output = debug_grid(frame, edges, masked, overlay) if debug else overlay
    if save:
        out_path = os.path.splitext(path)[0] + "_lanes.jpg"
        cv2.imwrite(out_path, output)
        print(f"[OK] Saved: {out_path}")
    cv2.imshow("Lane Detection - press any key to close", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(path: str, debug: bool, save: bool) -> None:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {path}", file=sys.stderr)
        sys.exit(1)
    out_path = (os.path.splitext(path)[0] + "_lanes.mp4") if save else None
    _run_stream(cap, debug, out_path, "Lane Detection - video (Q to quit, D to toggle debug)")


def run_webcam(debug: bool, save: bool) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] No webcam found.", file=sys.stderr)
        sys.exit(1)
    print("[INFO] Webcam active. Q to quit, D to toggle debug view.")
    out_path = "webcam_lanes.mp4" if save else None
    _run_stream(cap, debug, out_path, "Lane Detection - webcam (Q to quit, D to toggle debug)")


def _run_stream(cap, debug: bool, save_path: Optional[str], window: str) -> None:
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = LaneTracker()
    writer  = (cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"),
                               fps_in, (w, h)) if save_path else None)

    frame_count = 0
    last = time.perf_counter()
    fps  = 0.0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now

            overlay, edges, masked = process_frame(frame, tracker, fps, return_stages=True)
            if writer is not None:
                writer.write(overlay)
            display = debug_grid(frame, edges, masked, overlay) if debug else overlay
            cv2.imshow(window, display)

            frame_count += 1
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                debug = not debug
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    msg = f"[OK] Processed {frame_count} frames"
    if save_path:
        msg += f" -> {save_path}"
    print(msg)


# ── GUI (Tkinter + Pillow) ───────────────────────────────────────────

def launch_gui() -> None:
    """Open a small desktop GUI with file pickers, webcam button, and embedded live preview."""
    import tkinter as tk
    from tkinter import filedialog
    from PIL import Image, ImageTk

    state = {"cap": None, "tracker": None, "running": False, "after_id": None}

    def stop_stream() -> None:
        state["running"] = False
        if state["after_id"] is not None:
            root.after_cancel(state["after_id"])
            state["after_id"] = None
        if state["cap"] is not None:
            state["cap"].release()
            state["cap"] = None

    def display(bgr: np.ndarray) -> None:
        max_w, max_h = 1280, 720
        h, w = bgr.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.config(image=photo)
        canvas.image = photo  # retain reference

    def open_image() -> None:
        stop_stream()
        path = filedialog.askopenfilename(
            title="Open road image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")],
        )
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            status.set(f"Failed to load: {path}")
            return
        overlay, edges, masked = process_frame(frame, return_stages=True)
        display(debug_grid(frame, edges, masked, overlay) if debug_var.get() else overlay)
        status.set(f"Image: {os.path.basename(path)}  ({frame.shape[1]}x{frame.shape[0]})")

    def open_video() -> None:
        stop_stream()
        path = filedialog.askopenfilename(
            title="Open road video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.webm")],
        )
        if not path:
            return
        start_stream(cv2.VideoCapture(path), f"Video: {os.path.basename(path)}")

    def start_webcam() -> None:
        stop_stream()
        cap = cv2.VideoCapture(0)
        start_stream(cap, "Webcam")

    def start_stream(cap, label: str) -> None:
        if not cap.isOpened():
            status.set("Cannot open source.")
            cap.release()
            return
        state["cap"]     = cap
        state["tracker"] = LaneTracker()
        state["running"] = True
        status.set(f"{label}  — Stop to halt.")
        step()

    def step() -> None:
        if not state["running"] or state["cap"] is None:
            return
        ret, frame = state["cap"].read()
        if not ret:
            stop_stream()
            status.set(status.get().split("  —")[0] + "  — finished.")
            return
        overlay, edges, masked = process_frame(frame, state["tracker"], return_stages=True)
        display(debug_grid(frame, edges, masked, overlay) if debug_var.get() else overlay)
        state["after_id"] = root.after(15, step)

    root = tk.Tk()
    root.title("Lane Detection — Self-Driving Cars")
    root.configure(bg="#1e1e1e")
    root.geometry("1100x820")

    header = tk.Frame(root, bg="#1e1e1e")
    header.pack(fill=tk.X, padx=14, pady=(14, 6))
    tk.Label(header, text="Road Lane Detection",
             font=("Segoe UI", 20, "bold"), fg="#ffffff", bg="#1e1e1e").pack(side=tk.LEFT)
    tk.Label(header, text="   Canny + HSV colour filter + Hough transform",
             font=("Segoe UI", 10), fg="#9aa0a6", bg="#1e1e1e").pack(side=tk.LEFT, pady=(10, 0))

    controls = tk.Frame(root, bg="#1e1e1e")
    controls.pack(fill=tk.X, padx=14, pady=8)
    primary = dict(font=("Segoe UI", 11), bg="#0a84ff", fg="white", relief=tk.FLAT,
                   activebackground="#1f9fff", padx=18, pady=8, borderwidth=0, cursor="hand2")
    secondary = dict(font=("Segoe UI", 11), bg="#3a3a3a", fg="white", relief=tk.FLAT,
                     activebackground="#555555", padx=18, pady=8, borderwidth=0, cursor="hand2")
    tk.Button(controls, text="Open Image",   command=open_image,   **primary).pack(side=tk.LEFT, padx=4)
    tk.Button(controls, text="Open Video",   command=open_video,   **primary).pack(side=tk.LEFT, padx=4)
    tk.Button(controls, text="Start Webcam", command=start_webcam, **primary).pack(side=tk.LEFT, padx=4)
    tk.Button(controls, text="Stop",         command=stop_stream,  **secondary).pack(side=tk.LEFT, padx=4)

    debug_var = tk.BooleanVar()
    tk.Checkbutton(controls, text="Debug pipeline view", variable=debug_var,
                   bg="#1e1e1e", fg="white", selectcolor="#3a3a3a",
                   activebackground="#1e1e1e", activeforeground="white",
                   font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=14)

    canvas = tk.Label(root, bg="#000000")
    canvas.pack(padx=14, pady=8, expand=True, fill=tk.BOTH)

    status = tk.StringVar(value="Ready. Open an image, open a video, or start the webcam.")
    tk.Label(root, textvariable=status, anchor=tk.W,
             bg="#111111", fg="#cccccc", font=("Segoe UI", 9),
             padx=14, pady=6).pack(fill=tk.X, side=tk.BOTTOM)

    root.protocol("WM_DELETE_WINDOW", lambda: (stop_stream(), root.destroy()))
    root.mainloop()


# ── CLI ──────────────────────────────────────────────────────────────

class _Formatter(argparse.RawDescriptionHelpFormatter,
                 argparse.ArgumentDefaultsHelpFormatter):
    pass


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="lane_detection",
        description="Road lane detection using Canny edges, HSV colour filtering, and the Hough transform.",
        formatter_class=_Formatter,
        epilog=(
            "Examples:\n"
            "  python lane_detection.py                       # launch GUI\n"
            "  python lane_detection.py test_road.jpg         # process image\n"
            "  python lane_detection.py drive.mp4 --debug     # process video, debug view\n"
            "  python lane_detection.py webcam                # live webcam"
        ),
    )
    p.add_argument("source", nargs="?", default=None,
                   help="Path to image/video, or 'webcam'. Omit to launch the GUI.")
    p.add_argument("--gui",     action="store_true", help="Launch the desktop GUI explicitly.")
    p.add_argument("--debug",   action="store_true", help="Show the 4-panel pipeline diagnostic view.")
    p.add_argument("--no-save", action="store_true", help="Do not write an annotated output file.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.gui or args.source is None:
        launch_gui()
        return
    save  = not args.no_save
    src   = args.source
    lower = src.lower()
    if lower == "webcam":
        run_webcam(args.debug, save)
    elif lower.endswith((".jpg", ".jpeg", ".png", ".bmp")):
        run_image(src, args.debug, save)
    else:
        run_video(src, args.debug, save)


if __name__ == "__main__":
    main()
