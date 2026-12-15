"""Image loading. Every image in the project is an RGB uint8 NumPy array."""
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_rgb(path: Path) -> np.ndarray:
    """Read an image file with OpenCV (safe for non-ASCII Windows paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_upload(data: bytes, max_side: int = 1600) -> np.ndarray:
    """Decode an uploaded photo, honour phone EXIF rotation and limit its size."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
            upright.thumbnail((max_side, max_side))
            return np.array(upright)
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("The file is not a readable image.") from error


def resize(rgb: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
