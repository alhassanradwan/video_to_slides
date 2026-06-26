import cv2
from deepface import DeepFace


def detect_face_boxes(
    frame,
    detector_backend="yolov11n",
    expand_percentage=25,
):
    """
    Detect faces in an OpenCV BGR frame using DeepFace.

    Returns:
        List of boxes in format:
        [(x, y, w, h), ...]
    """

    height, width = frame.shape[:2]

    try:
        face_objs = DeepFace.extract_faces(
            img_path=frame,
            detector_backend=detector_backend,
            enforce_detection=False,
            align=False,
            expand_percentage=expand_percentage,
        )
    except Exception as e:
        print("Face detection failed:", str(e))
        return []

    boxes = []

    for face_obj in face_objs:
        facial_area = face_obj.get("facial_area", None)

        if not facial_area:
            continue

        x = int(facial_area.get("x", 0))
        y = int(facial_area.get("y", 0))
        w = int(facial_area.get("w", 0))
        h = int(facial_area.get("h", 0))

        if w <= 0 or h <= 0:
            continue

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
    """
    Return a copy of the frame with detected face boxes masked.
    This should be used only for comparison, not for final output.
    """

    masked_frame = frame.copy()

    for x, y, w, h in boxes:
        cv2.rectangle(
            masked_frame,
            (x, y),
            (x + w, y + h),
            fill_color,
            thickness=-1,
        )

    return masked_frame


def mask_faces_for_comparison(
    frame,
    detector_backend="yolov11n",
    expand_percentage=25,
    fill_color=(0, 0, 0),
):
    """
    Detect and mask faces in one frame.

    Use this before pHash comparison when comparing one image independently.
    """

    boxes = detect_face_boxes(
        frame,
        detector_backend=detector_backend,
        expand_percentage=expand_percentage,
    )

    masked_frame = mask_face_boxes(
        frame,
        boxes,
        fill_color=fill_color,
    )

    return masked_frame, boxes


def mask_faces_for_pair_comparison(
    frame_a,
    frame_b,
    detector_backend="yolov11n",
    expand_percentage=25,
    fill_color=(0, 0, 0),
):
    """
    Detect faces in both frames, then mask the union of both face boxes
    on both frames.

    This is better for SSIM/skimage pair comparison because both images
    ignore the same regions.
    """

    boxes_a = detect_face_boxes(
        frame_a,
        detector_backend=detector_backend,
        expand_percentage=expand_percentage,
    )

    boxes_b = detect_face_boxes(
        frame_b,
        detector_backend=detector_backend,
        expand_percentage=expand_percentage,
    )

    all_boxes = boxes_a + boxes_b

    masked_a = mask_face_boxes(
        frame_a,
        all_boxes,
        fill_color=fill_color,
    )

    masked_b = mask_face_boxes(
        frame_b,
        all_boxes,
        fill_color=fill_color,
    )

    return masked_a, masked_b, all_boxes