"""
Direct test to see where files are going
"""
import os
from bg_modeling import capture_slides_bg_modeling
from post_process import remove_duplicates
from config import *

# Test with a small video
video_path = input("Enter path to a test video file: ").strip().strip('"')

if not os.path.exists(video_path):
    print(f"ERROR: Video file not found: {video_path}")
    exit(1)

# Create output directory
output_dir = "test_output"
if os.path.exists(output_dir):
    import shutil
    shutil.rmtree(output_dir)
os.makedirs(output_dir)

print(f"\n1. Capturing slides to: {output_dir}")
capture_slides_bg_modeling(
    video_path,
    output_dir,
    type_bgsub="KNN",
    frame_rate=1,
    history=FRAME_BUFFER_HISTORY,
    threshold=DIST_THRESH,
    MIN_PERCENT_THRESH=MIN_PERCENT,
    MAX_PERCENT_THRESH=MAX_PERCENT,
)

print(f"\n2. Checking files after capture...")
files_after_capture = [f for f in os.listdir(output_dir) if os.path.isfile(os.path.join(output_dir, f))]
print(f"   Found {len(files_after_capture)} files")
if files_after_capture:
    print(f"   Sample: {files_after_capture[:5]}")
else:
    print("   ERROR: No files found after capture!")
    exit(1)

print(f"\n3. Running duplicate detection...")
diff_threshold = int(HASH_SIZE * HASH_SIZE * (100 - SIM_THRESHOLD) / 100)
remove_duplicates(
    output_dir,
    HASH_SIZE,
    HASH_FUNC_DICT[HASH_FUNC],
    HASH_BUFFER_HISTORY,
    diff_threshold
)

print(f"\n4. Checking files after duplicate removal...")
files_after_removal = [f for f in os.listdir(output_dir) if os.path.isfile(os.path.join(output_dir, f))]
print(f"   Found {len(files_after_removal)} files")
if files_after_removal:
    print(f"   Sample: {files_after_removal[:5]}")
else:
    print("   WARNING: ALL files were removed!")

print("\nTest complete!")
