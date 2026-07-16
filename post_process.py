import os
import time
import cv2
import numpy as np
import imagehash
from collections import deque
from PIL import Image
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim

from config import (
    ENABLE_FACE_MASKING,
    FACE_MASK_FILL_COLOR,
    PHASH_SAME_THRESHOLD,
    PHASH_DIFFERENT_THRESHOLD,
    SSIM_SAME_THRESHOLD,
    SSIM_RESIZE_WIDTH,
)

from face_masking import mask_face_boxes


# Lightweight profiling of the dedup phase — reset per run, printed at the end,
# so we can see exactly where dedup time goes in each mode.
DEDUP_STATS = {}


def _reset_dedup_stats():
    DEDUP_STATS.clear()
    DEDUP_STATS.update({
        "comparisons": 0,
        "load_s": 0.0, "mask_s": 0.0, "phash_s": 0.0, "ssim_s": 0.0,
        "duplicate_by_phash": 0, "different_by_phash": 0,
        "duplicate_by_ssim": 0, "different_by_ssim": 0,
    })


def _print_dedup_stats(n_files):
    s = DEDUP_STATS
    print("\n" + "=" * 46)
    print("DEDUP PROFILE")
    print("=" * 46)
    print(f"  images: {n_files}   comparisons: {s['comparisons']}")
    print(f"  time loading images : {s['load_s']:.2f} s")
    print(f"  time masking        : {s['mask_s']:.2f} s")
    print(f"  time pHash          : {s['phash_s']:.2f} s")
    print(f"  time SSIM           : {s['ssim_s']:.2f} s")
    print(f"  decisions: dup_by_phash={s['duplicate_by_phash']}  "
          f"diff_by_phash={s['different_by_phash']}  "
          f"dup_by_ssim={s['duplicate_by_ssim']}  "
          f"diff_by_ssim={s['different_by_ssim']}")
    print("=" * 46 + "\n")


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


def _fractions_to_boxes(fractions, frame_shape):
    # Turn (fx, fy, fw, fh) fractions into pixel (x, y, w, h) boxes for this
    # frame's size, clamped to stay inside the frame.
    h, w = frame_shape[:2]
    boxes = []
    for (fx, fy, fw, fh) in fractions:
        x = max(0, int(fx * w))
        y = max(0, int(fy * h))
        bw = min(int(fw * w), w - x)
        bh = min(int(fh * h), h - y)
        if bw > 0 and bh > 0:
            boxes.append((x, y, bw, bh))
    return boxes


def _mask_single_frame(frame, enable_face_masking=ENABLE_FACE_MASKING, webcam_roi_fractions=None):
    # Black out the webcam panel on ONE slide (only if face masking is on and we
    # were handed the webcam location from capture). Otherwise return as-is — so
    # plain and Teams modes are hashed untouched.
    if not enable_face_masking or not webcam_roi_fractions:
        return frame
    boxes = _fractions_to_boxes(webcam_roi_fractions, frame.shape)
    return mask_face_boxes(frame, boxes, fill_color=FACE_MASK_FILL_COLOR)


def prepare_pair_for_comparison(
    frame_a,
    frame_b,
    enable_face_masking=ENABLE_FACE_MASKING,
    webcam_roi_fractions=None,
):
    # Kept for the standalone are_images_duplicate() path; the main loop now
    # masks each frame once via _mask_single_frame.
    return (
        _mask_single_frame(frame_a, enable_face_masking, webcam_roi_fractions),
        _mask_single_frame(frame_b, enable_face_masking, webcam_roi_fractions),
    )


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


def _hash_image_file(image_path, hash_size, hashfunc, enable_face_masking, webcam_roi_fractions):
    # Load a slide from disk, mask its webcam (if any), and fingerprint it.
    # Done ONCE per file; the hash is stored in the queue and reused after that.
    _t = time.perf_counter()
    frame = load_image_cv2(image_path)
    DEDUP_STATS["load_s"] += time.perf_counter() - _t

    _t = time.perf_counter()
    masked = _mask_single_frame(frame, enable_face_masking, webcam_roi_fractions)
    DEDUP_STATS["mask_s"] += time.perf_counter() - _t

    _t = time.perf_counter()
    image_hash = calculate_image_hash(masked, hash_size=hash_size, hashfunc=hashfunc)
    DEDUP_STATS["phash_s"] += time.perf_counter() - _t

    return image_hash


def _compare_hashes(hash_a, hash_b, path_a, path_b, enable_face_masking, webcam_roi_fractions):
    # Compare two ALREADY-COMPUTED hashes. Only reload the images if pHash is
    # uncertain and we need the SSIM fallback (the rare gray-zone case).
    DEDUP_STATS["comparisons"] += 1
    phash_distance = hash_a - hash_b

    if phash_distance <= PHASH_SAME_THRESHOLD:
        DEDUP_STATS["duplicate_by_phash"] += 1
        return True, {"decision": "duplicate_by_phash", "phash_distance": phash_distance, "ssim_score": None}

    if phash_distance >= PHASH_DIFFERENT_THRESHOLD:
        DEDUP_STATS["different_by_phash"] += 1
        return False, {"decision": "different_by_phash", "phash_distance": phash_distance, "ssim_score": None}

    # Gray zone: reload the two images and run SSIM.
    _t = time.perf_counter()
    frame_a = load_image_cv2(path_a)
    frame_b = load_image_cv2(path_b)
    DEDUP_STATS["load_s"] += time.perf_counter() - _t

    _t = time.perf_counter()
    masked_a = _mask_single_frame(frame_a, enable_face_masking, webcam_roi_fractions)
    masked_b = _mask_single_frame(frame_b, enable_face_masking, webcam_roi_fractions)
    DEDUP_STATS["mask_s"] += time.perf_counter() - _t

    try:
        _t = time.perf_counter()
        ssim_score = calculate_ssim_score(masked_a, masked_b)
        DEDUP_STATS["ssim_s"] += time.perf_counter() - _t
        is_duplicate = ssim_score >= SSIM_SAME_THRESHOLD
        DEDUP_STATS["duplicate_by_ssim" if is_duplicate else "different_by_ssim"] += 1
        return is_duplicate, {
            "decision": "duplicate_by_ssim" if is_duplicate else "different_by_ssim",
            "phash_distance": phash_distance,
            "ssim_score": ssim_score,
        }
    except Exception as e:
        print(f"ERROR in SSIM stage: {str(e)}")
        is_duplicate = phash_distance <= 15
        return is_duplicate, {
            "decision": "fallback_after_ssim_error",
            "phash_distance": phash_distance,
            "ssim_score": None,
            "error": str(e),
        }


def are_images_duplicate(
    image_path_a,
    image_path_b,
    hash_size=12,
    hashfunc=imagehash.phash,
    enable_face_masking=ENABLE_FACE_MASKING,
    webcam_roi_fractions=None,
):
    """
    Compare two slide screenshots.

    Returns:
        is_duplicate: bool
        info: dict
    """

    DEDUP_STATS["comparisons"] += 1
    _t = time.perf_counter()
    try:
        frame_a_original = load_image_cv2(image_path_a)
        frame_b_original = load_image_cv2(image_path_b)
    except Exception as e:
        print(f"ERROR loading images: {str(e)}")
        raise
    DEDUP_STATS["load_s"] += time.perf_counter() - _t

    # Mask the webcam panel ONCE for this pair (union of both frames' expanded
    # ROIs, painted on both frames). Reused for both the pHash and SSIM stages
    # so they always see the same masked region and faces are detected only once.
    _t = time.perf_counter()
    frame_a_masked, frame_b_masked = prepare_pair_for_comparison(
        frame_a_original,
        frame_b_original,
        enable_face_masking=enable_face_masking,
        webcam_roi_fractions=webcam_roi_fractions,
    )
    DEDUP_STATS["mask_s"] += time.perf_counter() - _t

    # Stage 1: pHash comparison
    _t = time.perf_counter()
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
        DEDUP_STATS["phash_s"] += time.perf_counter() - _t
    except Exception as e:
        print(f"ERROR in pHash stage: {str(e)}")
        raise

    if phash_distance <= PHASH_SAME_THRESHOLD:
        DEDUP_STATS["duplicate_by_phash"] += 1
        return True, {
            "decision": "duplicate_by_phash",
            "phash_distance": phash_distance,
            "ssim_score": None,
        }

    if phash_distance >= PHASH_DIFFERENT_THRESHOLD:
        DEDUP_STATS["different_by_phash"] += 1
        return False, {
            "decision": "different_by_phash",
            "phash_distance": phash_distance,
            "ssim_score": None,
        }

    # Stage 2: SSIM only when pHash is uncertain (reuse the same masked frames)
    try:
        _t = time.perf_counter()
        ssim_score = calculate_ssim_score(frame_a_masked, frame_b_masked)
        DEDUP_STATS["ssim_s"] += time.perf_counter() - _t

        is_duplicate = ssim_score >= SSIM_SAME_THRESHOLD
        DEDUP_STATS["duplicate_by_ssim" if is_duplicate else "different_by_ssim"] += 1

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
    webcam_roi_fractions=None,
):
    snapshots_files = sorted(
        [
            file
            for file in os.listdir(base_dir)
            if os.path.isfile(os.path.join(base_dir, file))
        ]
    )

    _reset_dedup_stats()
    print(f"*** DEBUG: Starting duplicate detection on {len(snapshots_files)} files ***")
    print(f"Settings: hash_size={hash_size}, queue_len={queue_len}, threshold={threshold}")

    reference_queue = deque([], maxlen=queue_len)   # holds (filename, hash) pairs
    duplicates = []
    num_duplicates = 0

    print("---" * 5, "Finding similar files", "---" * 5)

    with tqdm(snapshots_files) as t:
        for idx, file in enumerate(t):
            current_path = os.path.join(base_dir, file)
            duplicate = False

            # Load + mask + hash this file ONCE; reuse the hash for every comparison.
            try:
                current_hash = _hash_image_file(
                    current_path, hash_size, hashfunc,
                    enable_face_masking, webcam_roi_fractions,
                )
            except Exception as e:
                print(f"Skipping {file}: {str(e)}")
                continue

            # DEBUG: Show first few comparisons
            if idx < 3:
                print(f"\nProcessing file #{idx+1}: {file}")
                print(f"  Reference queue size: {len(reference_queue)}")
                print(f"  Queue contents: {[f for f, _ in reference_queue]}")

            for reference_file, reference_hash in reference_queue:
                reference_path = os.path.join(base_dir, reference_file)

                try:
                    is_duplicate, info = _compare_hashes(
                        reference_hash,
                        current_hash,
                        reference_path,
                        current_path,
                        enable_face_masking,
                        webcam_roi_fractions,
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
                reference_queue.append((file, current_hash))
                if idx < 3:
                    print(f"  -> UNIQUE, added to reference queue")

    _print_dedup_stats(len(snapshots_files))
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
    webcam_roi_fractions=None,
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
        webcam_roi_fractions=webcam_roi_fractions,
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