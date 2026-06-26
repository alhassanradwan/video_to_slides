import gradio as gr
import os
import validators
from imutils import paths
from config import *
from download_video import download_video
from bg_modeling import capture_slides_bg_modeling
from post_process import remove_duplicates
from utils import create_output_directory, convert_slides_to_pdf, get_video_name


def process(video_path, bg_type, frame_rate, enable_face_masking):
    """
    Simplified processing function with only essential parameters.
    Uses default values from config for other settings.
    """
    output_dir_path = "output_results"
    output_dir_path = create_output_directory(video_path, output_dir_path, bg_type)

    # Set threshold based on algorithm type
    if bg_type.lower() == "knn":
        thresh = DIST_THRESH
    else:  # GMG
        thresh = DEC_THRESH

    # Process video using background modeling
    capture_slides_bg_modeling(
        video_path,
        output_dir_path,
        type_bgsub=bg_type,
        frame_rate=frame_rate,
        history=FRAME_BUFFER_HISTORY,
        threshold=thresh,
        MIN_PERCENT_THRESH=MIN_PERCENT,
        MAX_PERCENT_THRESH=MAX_PERCENT,
    )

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
    remove_duplicates(
        output_dir_path, 
        HASH_SIZE, 
        HASH_FUNC_DICT[HASH_FUNC], 
        HASH_BUFFER_HISTORY, 
        diff_threshold,
        enable_face_masking=enable_face_masking,
    )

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
    vid_file_name = get_video_name(video_path)
    pdf_path = os.path.join(output_dir_path, f"{vid_file_name}_{bg_type}.pdf")
    
    if len(image_list) == 0:
        raise ValueError(f"No images found in {output_dir_path} to convert to PDF")
    
    convert_slides_to_pdf(output_dir_path, pdf_path)

    # Clean up temporary files AFTER PDF is created
    os.remove(video_path)
    for image_path in paths.list_images(output_dir_path):
        os.remove(image_path)
    
    return pdf_path


def process_file(file_obj, bg_type, frame_rate, enable_face_masking):
    """Process uploaded video file."""
    return process(file_obj.name, bg_type, frame_rate, enable_face_masking)


def process_via_url(url, bg_type, frame_rate, enable_face_masking):
    """Process video from URL."""
    if validators.url(url):
        video_path = download_video(url)
        if video_path is None:
            raise gr.Error("An error occurred while downloading the video, please try again later")
        return process(video_path, bg_type, frame_rate, enable_face_masking)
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
        2. Choose the algorithm (KNN or MOG2)
        3. Select how many frames to skip (frame rate)
        4. Click to process and download your PDF!
        
        **Note:** Processing takes time (~half the video length), please be patient!
        """
    )
    
    with gr.Row():
        with gr.Column():
            # Algorithm choice
            bg_type = gr.Radio(
                choices=["KNN", "GMG"],
                value="MOG2",
                label="Algorithm",
                info="Choose background subtraction algorithm"
            )
            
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
                info="Mask faces only when comparing slides to reduce duplicate mismatches"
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
    
    # Examples
    gr.Markdown("### 📚 Try These Examples")
    gr.Examples(
        examples=[
            ["https://www.youtube.com/watch?v=bfmFfD2RIcg", "GMG", 1, True],
            ["https://www.youtube.com/watch?v=EEo10bgsh0k", "KNN", 2, True],
        ],
        inputs=[file_url, bg_type, frame_rate, face_masking],
        label="Sample Videos"
    )
    
    # Connect events
    file_url.submit(
        process_via_url,
        inputs=[file_url, bg_type, frame_rate, face_masking],
        outputs=file_output
    )
    
    upload_button.upload(
        process_file,
        inputs=[upload_button, bg_type, frame_rate, face_masking],
        outputs=file_output
    )

#