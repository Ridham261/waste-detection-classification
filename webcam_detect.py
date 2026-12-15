"""Real-time webcam detection and classification. Press q to quit.

Run from the project root:  python -m scripts.webcam_detect
Needs a trained model and requirements-yolo.txt.
"""
import argparse

import cv2

from waste_ai import config, detect
from waste_ai.predict import Classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", choices=list(config.MODEL_FILES), default="mobilenet_v2")
    args = parser.parse_args()

    if not detect.is_available():
        raise SystemExit("Install the optional packages: pip install -r requirements-yolo.txt")
    classifier = Classifier(args.model)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, labels = [], []
            for item in detect.detect(rgb):
                x1, y1, x2, y2 = item["box"]
                result = classifier.predict(rgb[y1:y2, x1:x2])
                label = result.label if result.confidence >= config.LOW_CONFIDENCE else "unsure"
                boxes.append(item["box"])
                labels.append(f"{label} {result.confidence:.0%}")
            shown = detect.annotate(rgb, boxes, labels)
            cv2.imshow("Waste detection (q to quit)", cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
