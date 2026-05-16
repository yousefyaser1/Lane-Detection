"""Generates a synthetic dashcam-style road image with lane markings."""
import cv2
import numpy as np

W, H = 960, 540
img = np.zeros((H, W, 3), dtype=np.uint8)

# Sky gradient (light blue)
for y in range(int(H * 0.45)):
    t = y / (H * 0.45)
    color = (int(200 - 60 * t), int(210 - 50 * t), int(230 - 30 * t))
    img[y, :] = color

# Road surface (dark grey)
road_pts = np.array([
    [0, H], [int(W * 0.25), int(H * 0.45)],
    [int(W * 0.75), int(H * 0.45)], [W, H]
], dtype=np.int32)
cv2.fillPoly(img, [road_pts], (60, 60, 65))

# Grass/shoulder (green)
left_grass = np.array([[0, H], [0, int(H * 0.45)], [int(W * 0.25), int(H * 0.45)]], np.int32)
right_grass = np.array([[W, H], [W, int(H * 0.45)], [int(W * 0.75), int(H * 0.45)]], np.int32)
cv2.fillPoly(img, [left_grass], (34, 100, 34))
cv2.fillPoly(img, [right_grass], (34, 100, 34))

# Left solid white lane line
cv2.line(img, (int(W * 0.30), H), (int(W * 0.42), int(H * 0.47)), (220, 220, 220), 6)

# Right solid white lane line
cv2.line(img, (int(W * 0.70), H), (int(W * 0.58), int(H * 0.47)), (220, 220, 220), 6)

# Centre dashed yellow lane
dash_count = 8
for i in range(dash_count):
    t1 = i / dash_count
    t2 = (i + 0.5) / dash_count
    x1 = int(W * 0.50 + (0.50 - 0.50) * t1)
    y1 = int(H - (H - H * 0.47) * t1)
    x2 = int(W * 0.50 + (0.50 - 0.50) * t2)
    y2 = int(H - (H - H * 0.47) * t2)
    cv2.line(img, (x1, y1), (x2, y2), (0, 220, 220), 4)

# Slight perspective blur
img = cv2.GaussianBlur(img, (3, 3), 0)

out = "C:/Users/A/Downloads/lane_detection/test_road.jpg"
cv2.imwrite(out, img)
print(f"Saved: {out}")
