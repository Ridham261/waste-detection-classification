"""Handcrafted features for the classical models: HOG (shape) + HSV histogram (colour)."""
import cv2
import numpy as np

HOG_SIZE = 128
COLOR_BINS = (8, 4, 4)  # hue, saturation, value

_hog = cv2.HOGDescriptor(
    (HOG_SIZE, HOG_SIZE),  # window
    (16, 16),  # block
    (8, 8),  # block stride
    (8, 8),  # cell
    9,  # orientation bins
)


def extract(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb, (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_AREA)
    shape = _hog.compute(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)).ravel()

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    histogram = cv2.calcHist([hsv], [0, 1, 2], None, list(COLOR_BINS), [0, 180, 0, 256, 0, 256])
    colour = histogram.ravel() / (HOG_SIZE * HOG_SIZE)

    return np.concatenate([shape, colour]).astype(np.float32)
