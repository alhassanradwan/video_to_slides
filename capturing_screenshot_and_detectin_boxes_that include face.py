"""
Standalone visual test: detect face + webcam region on a screenshot.

Draws THREE boxes so you can compare approaches side by side:
  - Yellow thin   = raw face box from DeepFace (expand_percentage applied)
  - Yellow thick  = face box extended to nearest corner  (current project logic)
  - Green thick   = face box expanded into full webcam ROI  (new logic under test)

Usage:
    python "capturing_screenshot_and_detectin_boxes_that include face.py" path/to/image.jpg

Output: <original_name>_boxes.jpg  (auto-opened in default viewer)

This file does NOT modify any project code - it is for inspection only.
"""

import sys
import os
import subprocess
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from face_masking import detect_face_boxes
from config import FACE_DETECTOR_BACKEND, FACE_MASK_EXPAND_PERCENT


# ---------- current project logic (bg_modeling.py) ----------
def _extend_box_to_corner(box, frame_w, frame_h):
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0

    near_x_edge = cx < 0.35 * frame_w or cx > 0.65 * frame_w
    near_y_edge = cy < 0.35 * frame_h or cy > 0.65 * frame_h
    if not (near_x_edge and near_y_edge):
        return box

    if cx > frame_w / 2.0:
        x0, x1 = x, frame_w
    else:
        x0, x1 = 0, x + w
    if cy > frame_h / 2.0:
        y0, y1 = y, frame_h
    else:
        y0, y1 = 0, y + h

    return (x0, y0, x1 - x0, y1 - y0)


# ---------- new logic under test ----------
def expand_face_to_webcam_roi(
    face_box,
    frame_shape,
    left_ratio=1.2,
    right_ratio=1.2,
    top_ratio=0.4,
    bottom_ratio=0.8,
    min_w_frac=0.12,
    min_h_frac=0.16,
    max_w_frac=0.45,
    max_h_frac=0.55,
):
    x, y, w, h = face_box
    frame_h, frame_w = frame_shape[:2]

    x0 = x - left_ratio * w
    x1 = x + w + right_ratio * w
    y0 = y - top_ratio * h
    y1 = y + h + bottom_ratio * h

    roi_w = x1 - x0
    roi_h = y1 - y0

    min_roi_w = min_w_frac * frame_w
    min_roi_h = min_h_frac * frame_h

    if roi_w < min_roi_w:
        cx = (x0 + x1) / 2
        x0 = cx - min_roi_w / 2
        x1 = cx + min_roi_w / 2

    if roi_h < min_roi_h:
        cy = (y0 + y1) / 2
        y0 = cy - min_roi_h / 2
        y1 = cy + min_roi_h / 2

    max_roi_w = max_w_frac * frame_w
    max_roi_h = max_h_frac * frame_h

    roi_w = x1 - x0
    roi_h = y1 - y0

    if roi_w > max_roi_w:
        cx = (x0 + x1) / 2
        x0 = cx - max_roi_w / 2
        x1 = cx + max_roi_w / 2

    if roi_h > max_roi_h:
        cy = (y0 + y1) / 2
        y0 = cy - max_roi_h / 2
        y1 = cy + max_roi_h / 2

    x0 = max(0, int(x0))
    y0 = max(0, int(y0))
    x1 = min(frame_w, int(x1))
    y1 = min(frame_h, int(y1))

    return (x0, y0, x1 - x0, y1 - y0)
# ----------------------------------------------------------


def load_image(path):
    with open(path, "rb") as f:
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def draw_boxes(image_path):
    img = load_image(image_path)
    H, W = img.shape[:2]

    print(f"Image size: {W}x{H}")
    print(f"Running face detection (backend={FACE_DETECTOR_BACKEND}, expand={FACE_MASK_EXPAND_PERCENT}%) ...")

    boxes = detect_face_boxes(
        img,
        detector_backend=FACE_DETECTOR_BACKEND,
        expand_percentage=FACE_MASK_EXPAND_PERCENT,
    )

    real_boxes = [b for b in boxes if b[2] * b[3] < 0.85 * W * H]
    print(f"Detected {len(boxes)} face box(es), {len(real_boxes)} kept after size filter.")

    output = img.copy()
    YELLOW = (0, 255, 255)
    GREEN  = (0, 220, 0)

    for i, box in enumerate(real_boxes):
        x, y, w, h = box

        corner_box = _extend_box_to_corner(box, W, H)
        cx, cy, cw, ch = corner_box

        roi_box = expand_face_to_webcam_roi(box, img.shape)
        rx, ry, rw, rh = roi_box

        area_face   = round(100.0 * w  * h  / (W * H), 1)
        area_corner = round(100.0 * cw * ch / (W * H), 1)
        area_roi    = round(100.0 * rw * rh / (W * H), 1)

        print(f"  Box {i+1}:")
        print(f"    face   ({x},{y},{w},{h})     {area_face}% of frame")
        print(f"    corner ({cx},{cy},{cw},{ch})  {area_corner}% of frame  [yellow thick]")
        print(f"    roi    ({rx},{ry},{rw},{rh})  {area_roi}%  of frame  [green thick]")

        # Yellow thin = face detection box
        cv2.rectangle(output, (x, y), (x + w, y + h), YELLOW, 2)
        cv2.putText(output, f"face {area_face}%", (x + 4, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 2)

        # Yellow thick = old corner extension
        cv2.rectangle(output, (cx, cy), (cx + cw, cy + ch), YELLOW, 4)
        cv2.putText(output, f"corner {area_corner}%", (cx + 4, cy + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 2)

        # Green thick = new webcam ROI expansion
        cv2.rectangle(output, (rx, ry), (rx + rw, ry + rh), GREEN, 4)
        cv2.putText(output, f"roi {area_roi}%", (rx + 4, ry + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 2)

    if not real_boxes:
        print("  No face detected in this image.")

    base, _ = os.path.splitext(image_path)
    out_path = base + "_boxes.jpg"
    _, buf = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(out_path, "wb") as f:
        f.write(buf)

    print(f"\nSaved: {out_path}")

    try:
        subprocess.run(f'start "" "{out_path}"', shell=True, check=False)
    except Exception as e:
        print(f"Could not auto-open image: {e}")
        print(f"Open it manually at: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python "capturing_screenshot_and_detectin_boxes_that include face.py" <"C:\\Users\\Lenovo\\Pictures\\Screenshots\\Screenshot 2026-06-27 180822.png">')
        sys.exit(1)

    draw_boxes(sys.argv[1])
