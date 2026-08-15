import os
import re
import cv2
import shutil
import img2pdf
from imutils import paths

# PIL can also be used to convert the image set into PDFs.
# However, using PIL requires opening each of the images in the set.
# Hence img2pdf package was used, which is able to convert the entire image set into a PDF
# without opening at once.


def sanitize_file_name(string):
    """
    Sanitize filename to be safe for both the Windows filesystem and download
    URLs. Keeps alphanumeric, spaces, underscores, and hyphens.
    Replaces problematic characters with underscores.
    """
    # Replace characters that are problematic in Windows paths AND in URLs.
    # '#', '%', '&' are legal on disk but break download links when served by
    # the browser (e.g. '#' starts a URL fragment, truncating the request).
    sanitized_string = re.sub(r'[<>:"/\\|?*#%&]', '_', string)
    
    # Replace multiple spaces/underscores with single underscore
    sanitized_string = re.sub(r'[\s_]+', '_', sanitized_string)
    
    # Remove leading/trailing spaces and underscores
    sanitized_string = sanitized_string.strip(' _')
    
    # Limit length to avoid Windows path length issues (255 char limit per component)
    if len(sanitized_string) > 100:
        sanitized_string = sanitized_string[:100]
    
    # If string is empty after sanitization, use a default
    if not sanitized_string:
        sanitized_string = "video_output"
    
    return sanitized_string


def resize_image_frame(frame, resize_width):
    ht, wd, _ = frame.shape
    new_height = resize_width * ht / wd
    frame = cv2.resize(frame, (resize_width, int(new_height)), interpolation=cv2.INTER_AREA)

    return frame


def get_video_name(video_path):
    return video_path.rsplit(os.sep)[-1].split(".")[0]


def create_output_directory(video_path, output_path, type_bgsub):
    vid_file_name = get_video_name(video_path)
    output_dir_path = os.path.join(output_path, vid_file_name, type_bgsub)

    # Remove the output directory if there is already one.
    if os.path.exists(output_dir_path):
        shutil.rmtree(output_dir_path)

    # Create output directory.
    os.makedirs(output_dir_path, exist_ok=True)
    print("Output directory created...")
    print("Path:", output_dir_path)
    print("***" * 10, "\n")

    return output_dir_path


def convert_slides_to_pdf(img_dir, output_path=None):
    if not os.path.isdir(img_dir):
        print("The image directory doesn't exist!")
        return

    if output_path is None:
        pdf_file_name = os.path.basename(img_dir) + ".pdf"
        output_path = os.path.join(img_dir, pdf_file_name)
        print("Output PDF Path:", output_path)

    print("Converting captured slide images to PDF...")
    pdf_bytes = img2pdf.convert(sorted(paths.list_images(img_dir)))
    with open(output_path, "wb") as f:
        f.write(pdf_bytes)  # type: ignore[arg-type]

    print("PDF Created!")
    print("***" * 10, "\n")

    return output_path
