"""Optional object detection with a COCO-pretrained YOLO model.

YOLO only locates objects; MobileNetV2 (or another classifier) decides the waste
category of each crop. Needs:  pip install -r requirements-yolo.txt
"""
from functools import lru_cache

import cv2
import numpy as np

from . import config

WEIGHTS = config.MODELS_DIR / "yolov8n.pt"
# COCO classes that can plausibly be thrown away.
WASTE_LIKE = {
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "book", "vase", "scissors", "toothbrush",
}


def is_available() -> bool:
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _load():
    from ultralytics import YOLO

    # Ultralytics downloads the weights on first use if the file is missing.
    config.MODELS_DIR.mkdir(exist_ok=True)
    return YOLO(str(WEIGHTS))


def detect(rgb: np.ndarray, min_confidence: float = 0.35, max_objects: int = 8) -> list:
    """Return [{'box': (x1, y1, x2, y2), 'object': name}] for waste-like objects."""
    model = _load()
    # Ultralytics expects NumPy images in BGR order.
    result = model.predict(rgb[..., ::-1].copy(), conf=min_confidence, verbose=False)[0]
    found = []
    for box in result.boxes:
        name = result.names[int(box.cls)]
        if name not in WASTE_LIKE:
            continue
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        if x2 - x1 >= 20 and y2 - y1 >= 20:
            found.append({"box": (x1, y1, x2, y2), "object": name})
    return found[:max_objects]


def annotate(rgb: np.ndarray, boxes: list, labels: list) -> np.ndarray:
    canvas = rgb.copy()
    scale = max(0.5, rgb.shape[1] / 1000)
    for (x1, y1, x2, y2), label in zip(boxes, labels):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (30, 160, 70), max(2, int(3 * scale)))
        cv2.putText(
            canvas, label, (x1 + 4, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
            0.7 * scale, (30, 160, 70), max(1, int(2 * scale)), cv2.LINE_AA,
        )
    return canvas
