import cv2
import os
import imagehash
from PIL import Image
from tqdm import tqdm
from utils import resize_image_frame

JPEG_QUALITY = 75   # quality used for every saved slide


def _zero_boxes(image, boxes):
    # Paint the given (x, y, w, h) boxes black, in place.
    for (x, y, w, h) in boxes:
        image[y:y + h, x:x + w] = 0
    return image


def expand_face_to_webcam_roi(
    face_box,
    frame_shape,
    left_ratio=1.3,
    right_ratio=1.3,
    top_ratio=0.4,
    bottom_ratio=0.8,
    min_w_frac=0.12,
    min_h_frac=0.16,
    max_w_frac=0.45,
    max_h_frac=0.55,
):
    """
    We already detected the face, but his hands and shoulders can still move and
    that motion keeps blocking the frame from being taken. So we expand the box
    around the face, growing it symmetrically, so it covers the whole webcam
    panel and not only the face.
    """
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


def capture_slides_bg_modeling(
    video_path,
    output_dir_path,
    history,
    threshold,
    MIN_PERCENT_THRESH,
    MAX_PERCENT_THRESH,
    frame_rate=1,
    enable_face_masking=False,
    enable_teams_crop=False,
    teams_crop_keep_fraction=0.83,
    face_detect_interval=20,
):
    print("Using KNN for Background Modeling...")
    print("---" * 10)

    bg_sub = cv2.createBackgroundSubtractorKNN(
        history=history, dist2Threshold=threshold, detectShadows=False
    )

    # When face masking is enabled, detect the presenter's webcam/face region and
    # ignore its motion when deciding whether the slide has "settled". Otherwise a
    # constantly-moving talking head keeps the motion level high forever and almost
    # no screenshots are ever captured.
    detect_faces = enable_face_masking
    detect_face_boxes = None
    face_backend = ""
    face_expand = 0
    ignore_boxes = []
    processed_count = 0
    quiet_roi_count = 0     # consecutive frames where ROI had no motion
    QUIET_ROI_FRAMES = 10   # how many quiet frames before we re-detect
    webcam_roi_fractions = []   # webcam ROI(s) found here, as (fx,fy,fw,fh); reused by dedup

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

    # Skip saving a settled frame if it's the same slide we just saved. Runs in
    # all modes; when a webcam is present its region is masked out first so its
    # movement doesn't count. Stops the same slide being written to disk repeatedly.
    last_saved_hash = None
    SAME_SLIDE_HASH_DIST = 8   # pHash distance <= this = same slide -> skip
    CAPTURE_HASH_SIZE = 12

    # Capture video frames.
    cap = cv2.VideoCapture(video_path)

    # Raise (don't sys.exit) — exiting here would kill the whole Gradio server.
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_path}")

    frame_no = 0
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    prog_bar = tqdm(total=num_frames)

    # Loop over subsequent frames.
    while cap.isOpened():
        # grab() only advances the decoder (cheap, ~0.16 ms) without converting
        # the frame to a BGR array. We only pay for the full decode via
        # retrieve() (~2 ms) on frames we actually process. Skipped frames are
        # never fed to the background subtractor, so decoding them was pure
        # waste — this makes capture ~4x faster at higher frame rates with
        # identical output.
        ret = cap.grab()
        frame_no += 1

        if not ret:
            break
        if frame_no % frame_rate != 0:
            prog_bar.update(1)
            continue

        ret, frame = cap.retrieve()
        if not ret:
            break

        # Teams mode: drop the right participant sidebar BEFORE any processing,
        # so it affects both motion detection and the saved slide.
        if enable_teams_crop:
            cut_x = int(round(teams_crop_keep_fraction * frame.shape[1]))
            cut_x = max(1, min(frame.shape[1], cut_x))
            frame = frame[:, :cut_x]

        # Create a copy of the original frame.
        orig_frame = frame.copy()
        # Resize the frame keeping aspect ratio.
        frame = resize_image_frame(frame, resize_width=640)

        # Detect the webcam/face region once and reuse it for the whole video.
        # The presenter's panel is always in the same corner, so there is no need
        # to re-detect on every frame. We keep trying every face_detect_interval
        # processed frames until a face is found, then stop entirely.
        if detect_faces and not ignore_boxes:
            if processed_count % face_detect_interval == 0:
                boxes = detect_face_boxes(  # type: ignore[misc]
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
                    ignore_boxes = [
                        expand_face_to_webcam_roi(b, frame.shape) for b in boxes
                    ]
                    # Remember where the webcam is, as fractions of the frame, so
                    # dedup can black out the same spot later without re-detecting
                    # (the webcam is in the same place in every saved slide).
                    fh_lock, fw_lock = frame.shape[:2]
                    for (bx, by, bw, bh) in ignore_boxes:
                        frac = (bx / fw_lock, by / fh_lock, bw / fw_lock, bh / fh_lock)
                        if frac not in webcam_roi_fractions:
                            webcam_roi_fractions.append(frac)
                    print(f"Webcam region locked at frame {frame_no} — will not re-detect.")
            processed_count += 1

        # Apply each frame through the background subtractor.
        fg_mask = bg_sub.apply(frame)

        # When face masking is on and a webcam ROI is locked, peek at motion
        # inside it BEFORE erasing. If the ROI stays quiet for QUIET_ROI_FRAMES
        # consecutive frames the webcam has moved — clear the box so the initial
        # detection loop above will search for the new position.
        if detect_faces and ignore_boxes:
            roi_has_motion = False
            for (x, y, w, h) in ignore_boxes:
                crop = fg_mask[y:y + h, x:x + w]
                if crop.size > 0 and cv2.countNonZero(crop) / crop.size * 100 > 0.5:
                    roi_has_motion = True
                    break
            if roi_has_motion:
                quiet_roi_count = 0
            else:
                quiet_roi_count += 1
                if quiet_roi_count >= QUIET_ROI_FRAMES:
                    print(f"Webcam gone from ROI at frame {frame_no} — re-detecting.")
                    ignore_boxes = []
                    quiet_roi_count = 0

        # Zero out the webcam/face region so its constant motion does not stop
        # the slide area from being detected as "settled".
        _zero_boxes(fg_mask, ignore_boxes)

        # Compute the percentage of the Foreground mask.
        p_non_zero = (cv2.countNonZero(fg_mask) / (1.0 * fg_mask.size)) * 100

        # %age of non-zero pixels < MAX_PERCENT_THRESH, implies motion has stopped.
        # Therefore, capture the frame.
        if p_non_zero < MAX_PERCENT_THRESH and not capture_frame:
            capture_frame = True

            # Skip saving if this is the same slide we just saved (runs in ALL
            # modes). If a webcam ROI is locked (face masking), black it out
            # first so its movement doesn't fool the check; otherwise (plain or
            # Teams mode) hash the frame as-is — nothing is masked.
            masked_small = _zero_boxes(frame.copy(), ignore_boxes) if ignore_boxes else frame
            candidate_hash = imagehash.phash(
                Image.fromarray(cv2.cvtColor(masked_small, cv2.COLOR_BGR2RGB)),
                hash_size=CAPTURE_HASH_SIZE,
            )

            save_this = True
            if last_saved_hash is not None and (candidate_hash - last_saved_hash) <= SAME_SLIDE_HASH_DIST:
                save_this = False   # same slide as the last one saved
            else:
                last_saved_hash = candidate_hash

            if save_this:
                screenshots_count += 1

                jpg_filename = f"{screenshots_count:03}.jpg"
                out_file_path = os.path.join(output_dir_path, jpg_filename)

                # Try to write the file using cv2.imwrite
                success = cv2.imwrite(out_file_path, orig_frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

                # If cv2.imwrite fails (often due to Unicode path issues), use fallback method
                if not success or not os.path.exists(out_file_path):
                    try:
                        # Fallback: Use cv2.imencode + manual file writing
                        _, buffer = cv2.imencode('.jpg', orig_frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                        with open(out_file_path, 'wb') as f:
                            f.write(buffer.tobytes())

                        if os.path.exists(out_file_path):
                            print(f"Used fallback method to write: {jpg_filename}")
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

    # Hand the webcam location(s) back so dedup can mask them without re-detecting.
    return webcam_roi_fractions
