import os
import cv2
import numpy as np
import imagehash
from collections import deque
from PIL import Image
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim

from config import (
    ENABLE_FACE_MASKING,
    FACE_DETECTOR_BACKEND,
    FACE_MASK_EXPAND_PERCENT,
    FACE_MASK_FILL_COLOR,
    PHASH_SAME_THRESHOLD,
    PHASH_DIFFERENT_THRESHOLD,
    SSIM_SAME_THRESHOLD,
    SSIM_RESIZE_WIDTH,
)

from face_masking import (
    detect_face_boxes,
    mask_face_boxes,
)

from bg_modeling import expand_face_to_webcam_roi


# This file runs after screenshots are already extracted.
# It does not read the video.
# It reads saved screenshot images from a folder.
# It removes duplicate / very similar slide screenshots.
#
# New logic:
# 1. Use pHash first because it is fast.
# 2. If pHash is clearly same, mark duplicate.
# 3. If pHash is clearly different, keep image.
# 4. If pHash is uncertain, use SSIM/skimage.
# 5. Face areas are masked before comparison only.
#    The original saved image is NOT changed.


def cv2_frame_to_pil(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_frame)


def load_image_cv2(image_path):
    # cv2.imread() fails on non-ASCII paths (e.g. Arabic) on Windows because it
    # uses the ANSI file API and returns None. Read the bytes with Python's
    # open() (which handles Unicode paths) and decode them in memory instead.
    try:
        with open(image_path, "rb") as f:
            buffer = np.frombuffer(f.read(), dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception:
        frame = None

    if frame is None:
        raise ValueError(f"Unable to read image file: {image_path}")

    return frame


def resize_keep_aspect(frame, resize_width=640):
    height, width = frame.shape[:2]

    if width <= resize_width:
        return frame

    ratio = resize_width / float(width)
    new_height = int(height * ratio)

    return cv2.resize(
        frame,
        (resize_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def prepare_pair_for_comparison(
    frame_a,
    frame_b,
    enable_face_masking=ENABLE_FACE_MASKING,
):
    """
    Prepare two frames before comparison. Used for BOTH the pHash and the SSIM
    stage so they always see the same masked region.

    Why a pair (not per-image): we compare two images, so the masked area must
    be identical on both. Masking each frame independently puts the black box in
    a slightly different spot per frame (the presenter moves), which makes the
    mask itself a difference and breaks duplicate detection.

    Why the expanded webcam ROI (not just the face): the face box covers only
    the face. The moving body, chair and animated corner dials inside/around the
    webcam panel still differ between captures. Expanding each face box to the
    full webcam panel (the same logic used during capture) hides all of it.

    Steps:
      1. Detect faces in both frames.
      2. Expand every detection to its full webcam panel.
      3. Mask the UNION of all those panels on BOTH frames.
    """

    if not enable_face_masking:
        return frame_a, frame_b

    boxes_a = detect_face_boxes(
        frame_a,
        detector_backend=FACE_DETECTOR_BACKEND,
        expand_percentage=FACE_MASK_EXPAND_PERCENT,
    )
    boxes_b = detect_face_boxes(
        frame_b,
        detector_backend=FACE_DETECTOR_BACKEND,
        expand_percentage=FACE_MASK_EXPAND_PERCENT,
    )

    union_rois = (
        [expand_face_to_webcam_roi(box, frame_a.shape) for box in boxes_a]
        + [expand_face_to_webcam_roi(box, frame_b.shape) for box in boxes_b]
    )

    masked_a = mask_face_boxes(frame_a, union_rois, fill_color=FACE_MASK_FILL_COLOR)
    masked_b = mask_face_boxes(frame_b, union_rois, fill_color=FACE_MASK_FILL_COLOR)

    return masked_a, masked_b


def calculate_image_hash(frame, hash_size=12, hashfunc=imagehash.phash):
    """
    Calculate perceptual hash from an OpenCV BGR frame.
    """

    pil_image = cv2_frame_to_pil(frame)
    return hashfunc(pil_image, hash_size=hash_size)



def calculate_ssim_score(frame_a, frame_b, resize_width=SSIM_RESIZE_WIDTH):
    """
    Calculate SSIM/skimage similarity between two OpenCV BGR images.
    Returns a score between -1 and 1.
    Higher means more similar.
    """

    frame_a = resize_keep_aspect(frame_a, resize_width=resize_width)
    frame_b = resize_keep_aspect(frame_b, resize_width=resize_width)

    # Make both frames exactly the same size
    height = min(frame_a.shape[0], frame_b.shape[0])
    width = min(frame_a.shape[1], frame_b.shape[1])

    frame_a = cv2.resize(frame_a, (width, height), interpolation=cv2.INTER_AREA)
    frame_b = cv2.resize(frame_b, (width, height), interpolation=cv2.INTER_AREA)

    frame_a_rgb = cv2.cvtColor(frame_a, cv2.COLOR_BGR2RGB)
    frame_b_rgb = cv2.cvtColor(frame_b, cv2.COLOR_BGR2RGB)

    score = ssim(
        frame_a_rgb,
        frame_b_rgb,
        channel_axis=-1,
        data_range=255,
    )

    return score


def are_images_duplicate(
    image_path_a,
    image_path_b,
    hash_size=12,
    hashfunc=imagehash.phash,
    enable_face_masking=ENABLE_FACE_MASKING,
):
    """
    Compare two slide screenshots.

    Returns:
        is_duplicate: bool
        info: dict
    """

    try:
        frame_a_original = load_image_cv2(image_path_a)
        frame_b_original = load_image_cv2(image_path_b)
    except Exception as e:
        print(f"ERROR loading images: {str(e)}")
        raise

    # Mask the webcam panel ONCE for this pair (union of both frames' expanded
    # ROIs, painted on both frames). Reused for both the pHash and SSIM stages
    # so they always see the same masked region and faces are detected only once.
    frame_a_masked, frame_b_masked = prepare_pair_for_comparison(
        frame_a_original,
        frame_b_original,
        enable_face_masking=enable_face_masking,
    )

    # Stage 1: pHash comparison
    try:
        hash_a = calculate_image_hash(
            frame_a_masked,
            hash_size=hash_size,
            hashfunc=hashfunc,
        )

        hash_b = calculate_image_hash(
            frame_b_masked,
            hash_size=hash_size,
            hashfunc=hashfunc,
        )

        phash_distance = hash_a - hash_b
    except Exception as e:
        print(f"ERROR in pHash stage: {str(e)}")
        raise

    if phash_distance <= PHASH_SAME_THRESHOLD:
        return True, {
            "decision": "duplicate_by_phash",
            "phash_distance": phash_distance,
            "ssim_score": None,
        }

    if phash_distance >= PHASH_DIFFERENT_THRESHOLD:
        return False, {
            "decision": "different_by_phash",
            "phash_distance": phash_distance,
            "ssim_score": None,
        }

    # Stage 2: SSIM only when pHash is uncertain (reuse the same masked frames)
    try:
        ssim_score = calculate_ssim_score(frame_a_masked, frame_b_masked)

        is_duplicate = ssim_score >= SSIM_SAME_THRESHOLD

        return is_duplicate, {
            "decision": "duplicate_by_ssim" if is_duplicate else "different_by_ssim",
            "phash_distance": phash_distance,
            "ssim_score": ssim_score,
        }
    except Exception as e:
        print(f"ERROR in SSIM stage: {str(e)}")
        # If SSIM fails, fall back to phash-based decision
        # Use a conservative middle-ground threshold
        is_duplicate = phash_distance <= 15
        return is_duplicate, {
            "decision": "fallback_after_ssim_error",
            "phash_distance": phash_distance,
            "ssim_score": None,
            "error": str(e),
        }


def find_similar_images(
    base_dir,
    hash_size=8,
    hashfunc=imagehash.phash,
    queue_len=5,
    threshold=4,
    enable_face_masking=ENABLE_FACE_MASKING,
):
    snapshots_files = sorted(
        [
            file
            for file in os.listdir(base_dir)
            if os.path.isfile(os.path.join(base_dir, file))
        ]
    )

    print(f"*** DEBUG: Starting duplicate detection on {len(snapshots_files)} files ***")
    print(f"Settings: hash_size={hash_size}, queue_len={queue_len}, threshold={threshold}")

    reference_queue = deque([], maxlen=queue_len)
    duplicates = []
    num_duplicates = 0

    print("---" * 5, "Finding similar files", "---" * 5)

    with tqdm(snapshots_files) as t:
        for idx, file in enumerate(t):
            current_path = os.path.join(base_dir, file)
            duplicate = False

            # DEBUG: Show first few comparisons
            if idx < 3:
                print(f"\nProcessing file #{idx+1}: {file}")
                print(f"  Reference queue size: {len(reference_queue)}")
                print(f"  Queue contents: {list(reference_queue)}")

            for reference_file in reference_queue:
                reference_path = os.path.join(base_dir, reference_file)

                try:
                    is_duplicate, info = are_images_duplicate(
                        reference_path,
                        current_path,
                        hash_size=hash_size,
                        hashfunc=hashfunc,
                        enable_face_masking=enable_face_masking,
                    )
                    
                    # DEBUG: Show comparison details for first few
                    if idx < 3:
                        print(f"  Comparing with {reference_file}: {info}")
                        
                except Exception as e:
                    print(f"Skipping comparison {reference_file} vs {file}: {str(e)}")
                    continue

                if is_duplicate:
                    duplicate = True
                    if idx < 3:
                        print(f"  -> DUPLICATE detected!")
                    break

            if duplicate:
                duplicates.append(file)
                num_duplicates += 1
                t.set_postfix_str(f"Duplicate files: {num_duplicates}")
            else:
                reference_queue.append(file)
                if idx < 3:
                    print(f"  -> UNIQUE, added to reference queue")

    print(f"\n*** DEBUG: Duplicate detection complete ***")
    print(f"Reference queue final size: {len(reference_queue)}")
    print(f"Total duplicates found: {len(duplicates)}")
    
    return reference_queue, duplicates


def remove_duplicates(
    base_dir,
    hash_size=8,
    hashfunc=imagehash.phash,
    queue_len=5,
    threshold=4,
    enable_face_masking=ENABLE_FACE_MASKING,
):
    # DEBUG: List all files before processing
    print("*** DEBUG: Files before duplicate detection ***")
    all_files_before = sorted([f for f in os.listdir(base_dir) if os.path.isfile(os.path.join(base_dir, f))])
    print(f"Total files in directory: {len(all_files_before)}")
    if len(all_files_before) > 0:
        print(f"Sample files: {all_files_before[:10]}")
    print("***" * 10)
    
    reference_queue, duplicates = find_similar_images(
        base_dir,
        hash_size=hash_size,
        hashfunc=hashfunc,
        queue_len=queue_len,
        threshold=threshold,
        enable_face_masking=enable_face_masking,
    )

    # DEBUG: Show what was found
    print("*** DEBUG: After duplicate detection ***")
    print(f"Reference queue (files to KEEP): {list(reference_queue)}")
    print(f"Duplicates (files to DELETE): {duplicates[:10] if len(duplicates) > 10 else duplicates}")
    print(f"Total duplicates found: {len(duplicates)}")
    print("***" * 10)

    if not len(duplicates):
        print("No duplicates found!")
    else:
        print("Removing duplicates...")

        for dup_file in duplicates:
            file_path = os.path.join(base_dir, dup_file)

            if os.path.exists(file_path):
                print(f"  Deleting: {dup_file}")
                os.remove(file_path)
            else:
                print("Filepath:", file_path, "does not exist.")

        print("All duplicates removed!")

    # DEBUG: List all files after deletion
    print("*** DEBUG: Files after duplicate removal ***")
    all_files_after = sorted([f for f in os.listdir(base_dir) if os.path.isfile(os.path.join(base_dir, f))])
    print(f"Total files remaining: {len(all_files_after)}")
    if len(all_files_after) > 0:
        print(f"Sample remaining files: {all_files_after[:10]}")
    else:
        print("WARNING: ALL FILES WERE DELETED!")
    print("***" * 10, "\n")


if __name__ == "__main__":
    remove_duplicates("sample_1")