"""
Standalone visual test: crop the Teams right-hand sidebar from a frame.

In a Teams recording the participant/People panel sits on the RIGHT. Its video
tiles move constantly (keeps motion high -> slides never settle) and we don't
want it in the final slides. This script crops it off so you can eyeball the cut
before wiring it into the real pipeline.

The crop is defined as a PROPORTION of the width, not fixed pixels, so it works
on any resolution (720p, 1080p, your screenshot, etc.). "keep_fraction" = how
much of the LEFT side to keep. 0.83 keeps the left 83% and drops the right 17%.

Usage:
    python crop_sidebar_test.py "path/to/frame.jpg"
    python crop_sidebar_test.py "path/to/frame.jpg" 0.80     # tune the fraction

Output:
    <name>_cropped.jpg   the result (sidebar removed)   -> auto-opened
    <name>_cutline.jpg   the original with a red line showing where it cuts

This file does NOT modify any project code - it is for inspection only.
"""

import sys
import os
import subprocess
import cv2
import numpy as np

# How much of the LEFT side of the frame to keep (0-1). The rest (the right
# sidebar) is dropped. Override with the 2nd command-line argument.
DEFAULT_KEEP_FRACTION = 0.83


def load_image(path):
    # Unicode-safe read (cv2.imread fails on non-ASCII paths on Windows).
    with open(path, "rb") as f:
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def crop_sidebar(img, keep_fraction):
    """Return the frame with the right sidebar removed.

    Keeps columns [0, keep_fraction * width); full height is kept.
    """
    h, w = img.shape[:2]
    cut_x = int(round(keep_fraction * w))
    cut_x = max(1, min(w, cut_x))          # stay inside the image
    cropped = img[:, :cut_x]                # all rows, left columns only
    return cropped, cut_x


def save(path_base, suffix, image):
    out_path = path_base + suffix
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(out_path, "wb") as f:
        f.write(buf)
    return out_path


def main(image_path, keep_fraction):
    img = load_image(image_path)
    H, W = img.shape[:2]

    cropped, cut_x = crop_sidebar(img, keep_fraction)

    print(f"Input size : {W}x{H}")
    print(f"keep_fraction = {keep_fraction}  ->  cut at x = {cut_x}")
    print(f"Cropped size: {cropped.shape[1]}x{cropped.shape[0]}  "
          f"(removed {W - cut_x}px / {round(100 * (W - cut_x) / W, 1)}% from the right)")

    base, _ = os.path.splitext(image_path)

    # 1) the actual result
    out_cropped = save(base, "_cropped.jpg", cropped)

    # 2) a preview of the original with a red line at the cut, to help tuning
    preview = img.copy()
    cv2.line(preview, (cut_x, 0), (cut_x, H), (0, 0, 255), 3)
    cv2.putText(preview, f"cut x={cut_x} (keep {keep_fraction})", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    out_preview = save(base, "_cutline.jpg", preview)

    print(f"\nSaved result : {out_cropped}")
    print(f"Saved preview: {out_preview}")

    # Auto-open the result so you can see it immediately.
    try:
        subprocess.run(f'start "" "{out_cropped}"', shell=True, check=False)
    except Exception as e:
        print(f"Could not auto-open image: {e}")
        print(f"Open it manually at: {out_cropped}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python crop_sidebar_test.py "<image path>" [keep_fraction]')
        print('Example: python crop_sidebar_test.py "C:\\path\\testing AM.jpeg" 0.83')
        sys.exit(1)

    path = sys.argv[1]
    frac = float(sys.argv[2]) if len(sys.argv) >= 3 else DEFAULT_KEEP_FRACTION
    main(path, frac)
