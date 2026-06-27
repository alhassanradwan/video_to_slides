import cv2
import os
import sys
from tqdm import tqdm
from utils import resize_image_frame


def _extend_box_to_corner(box, frame_w, frame_h):
    """
    A webcam/face overlay is usually anchored to a corner, but face detection
    only finds the face itself. Extend the detected box out to its nearest frame
    corner so the whole webcam panel (shoulders, chair, background) is ignored,
    not just the face. Centered boxes are left unchanged.
    """
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0

    near_x_edge = cx < 0.35 * frame_w or cx > 0.65 * frame_w
    near_y_edge = cy < 0.35 * frame_h or cy > 0.65 * frame_h
    if not (near_x_edge and near_y_edge):
        return box

    if cx > frame_w / 2.0:
        x0, x1 = x, frame_w           # extend right
    else:
        x0, x1 = 0, x + w             # extend left
    if cy > frame_h / 2.0:
        y0, y1 = y, frame_h           # extend down
    else:
        y0, y1 = 0, y + h             # extend up

    return (x0, y0, x1 - x0, y1 - y0)


def capture_slides_bg_modeling(
    video_path,
    output_dir_path,
    type_bgsub,
    history,
    threshold,
    MIN_PERCENT_THRESH,
    MAX_PERCENT_THRESH,
    frame_rate=1,
    enable_face_masking=False,
    face_detect_interval=20,
):
    print(f"Using {type_bgsub} for Background Modeling...")
    print("---" * 10)

    if type_bgsub.upper() == "KNN":
        bg_sub = cv2.createBackgroundSubtractorKNN(
            history=history, dist2Threshold=threshold, detectShadows=False
        )
    else:
        print(f"Unknown background subtractor type: {type_bgsub}")
        print("Defaulting to KNN...")
        bg_sub = cv2.createBackgroundSubtractorKNN(
            history=history, dist2Threshold=threshold, detectShadows=False
        )

    # When face masking is enabled, detect the presenter's webcam/face region and
    # ignore its motion when deciding whether the slide has "settled". Otherwise a
    # constantly-moving talking head keeps the motion level high forever and almost
    # no screenshots are ever captured.
    detect_faces = enable_face_masking
    detect_face_boxes = None
    face_backend = None
    face_expand = 0
    ignore_boxes = []
    processed_count = 0

    if detect_faces:
        try:
            from face_masking import detect_face_boxes as _detect_face_boxes
            from config import FACE_DETECTOR_BACKEND, FACE_MASK_EXPAND_PERCENT
            detect_face_boxes = _detect_face_boxes
            face_backend = FACE_DETECTOR_BACKEND
            face_expand = FACE_MASK_EXPAND_PERCENT
            print("Face region masking ENABLED for capture (ignoring webcam motion).")
        except Exception as e:
            print("Face region masking unavailable, continuing without it:", str(e))
            detect_faces = False

    capture_frame = False
    screenshots_count = 0

    # Capture video frames.
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Unable to open video file: ", video_path)
        sys.exit()

    frame_no = 0
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    prog_bar = tqdm(total=num_frames)

    # Loop over subsequent frames.
    while cap.isOpened():
        ret, frame = cap.read()
        frame_no += 1

        if not ret:
            break
        if frame_no % frame_rate != 0:
            prog_bar.update(1)
            continue

        # Create a copy of the original frame.
        orig_frame = frame.copy()
        # Resize the frame keeping aspect ratio.
        frame = resize_image_frame(frame, resize_width=640)

        # Periodically (re)detect the webcam/face region so we can ignore its
        # motion. Detection is done on the resized frame, so the boxes already
        # match the foreground-mask coordinates.
        if detect_faces:
            if processed_count % face_detect_interval == 0:
                boxes = detect_face_boxes(
                    frame,
                    detector_backend=face_backend,
                    expand_percentage=face_expand,
                )
                # Drop boxes covering almost the whole frame: that is DeepFace's
                # "no face found" fallback, not a real webcam region.
                h_f, w_f = frame.shape[:2]
                boxes = [
                    b for b in boxes
                    if b[2] * b[3] < 0.85 * w_f * h_f
                ]
                if boxes:
                    # Extend each face box to its nearest corner so the whole
                    # webcam panel is ignored, not just the face.
                    ignore_boxes = [
                        _extend_box_to_corner(b, w_f, h_f) for b in boxes
                    ]
            processed_count += 1

        # Apply each frame through the background subtractor.
        fg_mask = bg_sub.apply(frame)

        # Zero out the webcam/face region so its constant motion does not stop
        # the slide area from being detected as "settled".
        for (x, y, w, h) in ignore_boxes:
            fg_mask[y:y + h, x:x + w] = 0

        # Compute the percentage of the Foreground mask."
        p_non_zero = (cv2.countNonZero(fg_mask) / (1.0 * fg_mask.size)) * 100

        # %age of non-zero pixels < MAX_PERCENT_THRESH, implies motion has stopped.
        # Therefore, capture the frame.
        if p_non_zero < MAX_PERCENT_THRESH and not capture_frame:
            capture_frame = True

            screenshots_count += 1

            png_filename = f"{screenshots_count:03}.jpg"
            out_file_path = os.path.join(output_dir_path, png_filename)
            
            # Try to write the file using cv2.imwrite
            success = cv2.imwrite(out_file_path, orig_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            
            # If cv2.imwrite fails (often due to Unicode path issues), use fallback method
            if not success or not os.path.exists(out_file_path):
                try:
                    # Fallback: Use cv2.imencode + manual file writing
                    _, buffer = cv2.imencode('.jpg', orig_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    with open(out_file_path, 'wb') as f:
                        f.write(buffer)
                    
                    if os.path.exists(out_file_path):
                        print(f"Used fallback method to write: {png_filename}")
                    else:
                        print(f"ERROR: Both methods failed for {out_file_path}")
                except Exception as e:
                    print(f"ERROR: Failed to write {out_file_path}: {str(e)}")
            
            prog_bar.set_postfix_str(f"Total Screenshots: {screenshots_count}")

        # p_non_zero >= MIN_PERCENT_THRESH, indicates motion/animations.
        # Hence wait till the motion across subsequent frames has settled down.
        elif capture_frame and p_non_zero >= MIN_PERCENT_THRESH:
            capture_frame = False

        prog_bar.update(1)

    # Release progress bar and video capture object.
    prog_bar.close()
    cap.release()
