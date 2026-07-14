"""
Finds the presenter's face / webcam box in a frame and blacks it out.
Just a small wrapper around DeepFace so the rest of the code doesn't have to
deal with DeepFace directly.

Two things get used from here:
  detect_face_boxes -> where are the faces
  mask_face_boxes   -> paint those boxes black (on a copy)

Detector is "yolov11n" (nano) = the small, fast YOLO model. 
"""

import cv2
from deepface import DeepFace


def detect_face_boxes(
    frame,
    detector_backend="yolov11n",
    expand_percentage=25, #this makes the box around the face grows symmetrically around the face.
):
    # Detect faces and return their boxes as a list of (x, y, w, h).
    height, width = frame.shape[:2]

    try:
        face_objs = DeepFace.extract_faces(
            img_path=frame,
            detector_backend=detector_backend,
            enforce_detection=False,              # don't crash when there's no face
            align=False,                          # we only need the box, not an aligned face
            expand_percentage=expand_percentage,  # grow the box a bit for edges
        )
    except Exception as e:
        print("Face detection failed:", str(e))
        return []

    boxes = []

    for face_obj in face_objs:  #loop through every detected face and get the box coordinates
        facial_area = face_obj.get("facial_area", None)

        if not facial_area:
            continue

        x = int(facial_area.get("x", 0))
        y = int(facial_area.get("y", 0))
        w = int(facial_area.get("w", 0))
        h = int(facial_area.get("h", 0))

        if w <= 0 or h <= 0:# throws away junk boxes 
            continue

        # Keep the box inside the frame — the expand above can push it off the edges.
        x = max(0, x)
        y = max(0, y)
        w = min(w, width - x)
        h = min(h, height - y)

        boxes.append((x, y, w, h))

    return boxes


def mask_face_boxes(
    frame,
    boxes,
    fill_color=(0, 0, 0),
):
    # Paint the boxes black on a COPY — we never touch the real slide image.
    masked_frame = frame.copy()

    for x, y, w, h in boxes:
        # thickness=-1 fills the rectangle instead of just outlining it
        cv2.rectangle(
            masked_frame,
            (x, y),
            (x + w, y + h),
            fill_color,
            thickness=-1,
        )

    return masked_frame

######################################################
