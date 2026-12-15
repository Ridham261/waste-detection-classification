"""Simple OpenCV image-quality checks. They warn the user; they never block."""
from dataclasses import dataclass

import cv2
import numpy as np

MIN_SIDE = 160
BLUR_THRESHOLD = 40.0  # variance of the Laplacian
DARK_THRESHOLD = 50.0  # mean grey level
BRIGHT_THRESHOLD = 235.0
CONTRAST_THRESHOLD = 15.0  # grey-level standard deviation


@dataclass
class QualityReport:
    sharpness: float
    brightness: float
    contrast: float
    issues: list

    @property
    def ok(self) -> bool:
        return not self.issues


def assess(rgb: np.ndarray) -> QualityReport:
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Measure sharpness at a fixed width so scores are comparable between photos.
    scale = 512 / width
    scaled = cv2.resize(gray, (512, max(1, round(height * scale))), interpolation=cv2.INTER_AREA)

    sharpness = float(cv2.Laplacian(scaled, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())

    issues = []
    if min(height, width) < MIN_SIDE:
        issues.append(f"Low resolution ({width}x{height}).")
    if sharpness < BLUR_THRESHOLD:
        issues.append("The image looks blurry. Hold the camera steady and refocus.")
    if brightness < DARK_THRESHOLD:
        issues.append("The image is very dark. Add more light.")
    elif brightness > BRIGHT_THRESHOLD:
        issues.append("The image is over-exposed. Reduce glare or direct light.")
    if contrast < CONTRAST_THRESHOLD:
        issues.append("Very low contrast. Use a background that differs from the item.")
    return QualityReport(sharpness, brightness, contrast, issues)
