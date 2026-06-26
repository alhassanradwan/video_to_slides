import cv2
import os
import sys
from tqdm import tqdm
from utils import resize_image_frame


def capture_slides_bg_modeling(
    video_path,
    output_dir_path,
    type_bgsub,
    history,
    threshold,
    MIN_PERCENT_THRESH,
    MAX_PERCENT_THRESH,
    frame_rate=1,
):
    print(f"Using {type_bgsub} for Background Modeling...")
    print("---" * 10)

    if type_bgsub.upper() == "KNN":
        bg_sub = cv2.createBackgroundSubtractorKNN(
            history=history, dist2Threshold=threshold, detectShadows=False
        )
    elif type_bgsub.upper() == "GMG":
        # GMG is deprecated in newer OpenCV, use MOG2 as alternative
        bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=threshold, detectShadows=False
        )
    else:
        print(f"Unknown background subtractor type: {type_bgsub}")
        print("Defaulting to MOG2...")
        bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=history, detectShadows=False
        )
    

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

        # Apply each frame through the background subtractor.
        fg_mask = bg_sub.apply(frame)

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
