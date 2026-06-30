import sys
import os

# Force CPU-only execution: hide the GPU from PyTorch / TensorFlow / ultralytics
# so DeepFace/YOLO face detection runs on CPU too. Must be set before any of
# those libraries are imported (they load via bg_modeling / post_process below).
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Force UTF-8 output so videos with non-ASCII names (e.g. Arabic) don't crash
# the pipeline on print(). The default Windows console codec (cp1252) cannot
# encode such characters and raises UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import gradio as gr
import time
import validators
from imutils import paths
from config import *
from download_video import download_video
from bg_modeling import capture_slides_bg_modeling
from post_process import remove_duplicates
from utils import create_output_directory, convert_slides_to_pdf, get_video_name, sanitize_file_name


def process(video_path, frame_rate, enable_face_masking, enable_teams_crop):
    """
    Simplified processing function with only essential parameters.
    Uses default values from config for other settings.
    """
    bg_type = "KNN"
    output_dir_path = "output_results"
    output_dir_path = create_output_directory(video_path, output_dir_path, bg_type)

    thresh = DIST_THRESH

    # Lightweight stage timing. perf_counter() costs microseconds, so it does
    # not slow the pipeline; the summary is printed at the very end (after the
    # PDF already exists).
    timings = {}
    t_start = time.perf_counter()

    # Process video using background modeling
    _t = time.perf_counter()
    capture_slides_bg_modeling(
        video_path,
        output_dir_path,
        type_bgsub=bg_type,
        frame_rate=frame_rate,
        history=FRAME_BUFFER_HISTORY,
        threshold=thresh,
        MIN_PERCENT_THRESH=MIN_PERCENT,
        MAX_PERCENT_THRESH=MAX_PERCENT,
        enable_face_masking=enable_face_masking,
        enable_teams_crop=enable_teams_crop,
        teams_crop_keep_fraction=TEAMS_CROP_KEEP_FRACTION,
    )
    timings["1. Capture (frame extraction)"] = time.perf_counter() - _t

    # DEBUG: Check files immediately after capture
    print("*** DEBUG: Files immediately after video capture ***")
    import os
    all_files_after_capture = os.listdir(output_dir_path)
    print(f"Total files in {output_dir_path}: {len(all_files_after_capture)}")
    if len(all_files_after_capture) > 0:
        print(f"Sample files: {all_files_after_capture[:10]}")
    else:
        print("WARNING: No files found after capture!")
    print("***" * 10)

    # Remove duplicate slides using default settings
    diff_threshold = int(HASH_SIZE * HASH_SIZE * (100 - SIM_THRESHOLD) / 100)
    _t = time.perf_counter()
    remove_duplicates(
        output_dir_path,
        HASH_SIZE,
        HASH_FUNC_DICT[HASH_FUNC],
        HASH_BUFFER_HISTORY,
        diff_threshold,
        enable_face_masking=enable_face_masking,
    )
    timings["2. Duplicate removal"] = time.perf_counter() - _t

    # DEBUG: Check what images exist before PDF conversion
    print("*** DEBUG: Checking images before PDF conversion ***")
    image_list = list(paths.list_images(output_dir_path))
    print(f"Found {len(image_list)} images in {output_dir_path}")
    if len(image_list) > 0:
        print("First few images:")
        for img in image_list[:5]:
            print(f"  - {img}")
    else:
        print("ERROR: No images found!")
        # List all files in the directory
        import os
        all_files = os.listdir(output_dir_path)
        print(f"All files in directory: {all_files}")
    print("***" * 10)

    # Convert to PDF BEFORE deleting images
    vid_file_name = sanitize_file_name(get_video_name(video_path))
    pdf_path = os.path.join(output_dir_path, f"{vid_file_name}_{bg_type}.pdf")
    
    if len(image_list) == 0:
        raise ValueError(f"No images found in {output_dir_path} to convert to PDF")
    
    _t = time.perf_counter()
    convert_slides_to_pdf(output_dir_path, pdf_path)
    timings["3. PDF conversion"] = time.perf_counter() - _t

    # Clean up temporary files AFTER PDF is created
    os.remove(video_path)
    for image_path in paths.list_images(output_dir_path):
        os.remove(image_path)

    # Print timing summary AFTER the PDF is ready, so it adds nothing to the run.
    total = time.perf_counter() - t_start
    print("\n" + "=" * 44)
    print("TIMING SUMMARY (per stage)")
    print("=" * 44)
    for name, secs in timings.items():
        print(f"  {name:<32}: {secs:8.2f} s")
    print("-" * 44)
    print(f"  {'TOTAL':<32}: {total:8.2f} s")
    print("=" * 44 + "\n")

    return pdf_path


def process_file(file_obj, frame_rate, enable_face_masking, enable_teams_crop):
    """Process uploaded video file."""
    return process(file_obj.name, frame_rate, enable_face_masking, enable_teams_crop)


def process_via_url(url, frame_rate, enable_face_masking, enable_teams_crop):
    """Process video from URL."""
    if validators.url(url):
        video_path = download_video(url)
        if video_path is None:
            raise gr.Error("An error occurred while downloading the video, please try again later")
        return process(video_path, frame_rate, enable_face_masking, enable_teams_crop)
    else:
        raise gr.Error("Please enter a valid video URL")


# Simple Gradio Interface with minimal options
with gr.Blocks(title="Video to Slides Converter") as demo:
    gr.Markdown(
        """
        # 🎥 Video to Slides Converter
        
        Convert your video presentation into PDF slides automatically.
        
        **How it works:**
        1. Upload a video file or enter a YouTube URL
        2. Select how many frames to skip (frame rate)
        3. Click to process and download your PDF!
        
        **Note:** Processing takes time (~half the video length), please be patient!
        """
    )
    
    with gr.Row():
        with gr.Column():
            # Frame rate selection
            frame_rate = gr.Slider(
                minimum=1,
                maximum=30,
                value=1,
                step=1,
                label="Frame Rate",
                info="Process 1 frame every N frames (higher = faster but may miss slides)"
            )

            face_masking = gr.Checkbox(
                value=ENABLE_FACE_MASKING,
                label="Enable face masking",
                info="Turn ON for videos with a presenter webcam: ignores the webcam's motion so slides get captured, and masks the face when comparing slides. Leave OFF for plain slide-only videos."
            )

            teams_mode = gr.Checkbox(
                value=ENABLE_TEAMS_CROP,
                label="Teams mode (crop sidebar)",
                info="Turn ON for Teams meeting recordings: crops the right participant panel off every frame so its motion doesn't block capture and it doesn't appear in slides."
            )
        
        with gr.Column():
            # Video input options
            gr.Markdown("### Upload Video")
            file_url = gr.Textbox(
                placeholder="Enter YouTube URL or video link...",
                label="Video URL",
                lines=1
            )
            upload_button = gr.UploadButton(
                "📁 Or Browse Local File",
                file_types=["video"]
            )
            
            # Output
            file_output = gr.File(label="📄 Download PDF Result")
    
    # Connect events
    file_url.submit(
        process_via_url,
        inputs=[file_url, frame_rate, face_masking, teams_mode],
        outputs=file_output
    )

    upload_button.upload(
        process_file,
        inputs=[upload_button, frame_rate, face_masking, teams_mode],
        outputs=file_output
    )

demo.queue().launch()