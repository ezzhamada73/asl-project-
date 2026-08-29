"""
Image Utility Helpers
Provides validation, format checking, and display preparation functions for static images.
"""

from PIL import Image, ImageOps
import io
from typing import Tuple, Optional

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_FILE_SIZE_MB = 10  # Maximum recommended file size for image upload


def validate_image_file(uploaded_file) -> Tuple[bool, str]:
    """
    Validates uploaded file against allowed image formats and size limit.
    Returns (is_valid, error_message).
    """
    if uploaded_file is None:
        return False, "No file uploaded."

    filename = uploaded_file.name.lower()
    ext = filename.split(".")[-1] if "." in filename else ""

    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Invalid format '.{ext}'. Allowed formats: JPG, JPEG, PNG."

    # Check file size
    file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        return False, f"File size ({file_size_mb:.1f} MB) exceeds maximum limit of {MAX_FILE_SIZE_MB} MB."

    try:
        image = Image.open(uploaded_file)
        image.verify()
        return True, ""
    except Exception as e:
        return False, f"Corrupted or invalid image file: {str(e)}"


def load_and_orient_image(uploaded_file) -> Optional[Image.Image]:
    """
    Reads an uploaded file buffer into PIL Image and corrects EXIF orientation.
    """
    try:
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)
        # Apply EXIF transpose to keep camera photo orientation correct
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except Exception:
        return None
