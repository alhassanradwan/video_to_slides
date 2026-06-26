import imagehash

# -------------- Initializations ---------------------

DOWNLOAD_DIR = "downloads"

# Background modeling settings
FRAME_BUFFER_HISTORY = 15
# Length of the frame buffer history to model background.

DEC_THRESH = 0.75
# GMG threshold value (GMG is deprecated in newer OpenCV versions).
# Now using MOG2 as alternative with varThreshold parameter.

DIST_THRESH = 100
# KNN threshold on the squared distance between the pixel and the sample
# to decide whether a pixel is close to that sample.

MIN_PERCENT = 0.15
# Percentage threshold to check if there is motion across subsequent frames.

MAX_PERCENT = 0.01
# Percentage threshold to determine if motion across frames has stopped.

# -------------- Post processing ---------------------

SIM_THRESHOLD = 96
# Minimum similarity threshold in percent.
# Example:
# 96 means two images are considered similar if they are at least 96% similar.

HASH_SIZE = 12
# Hash size to use for image hashing.
# For pHash:
# 8  = smaller/faster hash
# 12 = balanced
# 16 = more detailed/slower hash

HASH_FUNC = "phash"
# Default hash function to use for image hashing.

HASH_BUFFER_HISTORY = 5
# Number of previous unique image hashes used to find duplicate images.

HASH_FUNC_DICT = {
    "dhash": imagehash.dhash,
    "phash": imagehash.phash,
    "ahash": imagehash.average_hash,
    "difference hashing": imagehash.dhash,
    "perceptual hashing": imagehash.phash,
    "average hashing": imagehash.average_hash,
}

# -------------- Face masking before comparison ---------------------

ENABLE_FACE_MASKING = False
# If True, detected faces will be masked before pHash / SSIM comparison.
# This does NOT change the final saved slide image.
# It only changes the temporary image used for comparison.

FACE_DETECTOR_BACKEND = "yolov11n"
# DeepFace detector backend.
# Used to detect faces/webcam areas before comparison.

FACE_MASK_EXPAND_PERCENT = 25
# Expands the detected face box to also cover hair/head borders/webcam movement.
# Higher value = larger ignored area.

FACE_MASK_FILL_COLOR = (0, 0, 0)
# BGR color used by OpenCV to fill the face area in the comparison copy.
# (0, 0, 0) = black.

# ----------------------------------------------------
# -------------- Slide similarity comparison ---------------------

PHASH_SAME_THRESHOLD = 5
# If pHash distance is <= this value, consider images the same slide directly.
# Lower value = more strict (images must be more similar to be considered duplicates)

PHASH_DIFFERENT_THRESHOLD = 15
# If pHash distance is >= this value, consider images different directly.

SSIM_SAME_THRESHOLD = 0.90
# Used only in the gray area between PHASH_SAME_THRESHOLD and PHASH_DIFFERENT_THRESHOLD.
# If SSIM >= this value, consider images the same slide.
# Lower value = more aggressive duplicate detection

SSIM_RESIZE_WIDTH = 640
# Resize width before SSIM to make comparison faster and consistent.