"""One prediction interface for all three models."""
from dataclasses import dataclass

import joblib
import numpy as np
import torch

from . import config, features, gradcam, model as deep


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict


def available_models() -> list:
    return [name for name, path in config.MODEL_FILES.items() if path.exists()]


class Classifier:
    def __init__(self, name: str):
        path = config.MODEL_FILES[name]
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train the model first.")
        self.name = name
        # joblib files can run code when loaded: only load models you trained yourself.
        self.model = deep.load_checkpoint(path) if name == "mobilenet_v2" else joblib.load(path)

    def predict_proba(self, rgb: np.ndarray) -> np.ndarray:
        """Probabilities in config.CLASS_NAMES order."""
        if self.name == "mobilenet_v2":
            with torch.inference_mode():
                return self.model(deep.preprocess(rgb)).softmax(dim=1)[0].numpy()
        probabilities = np.zeros(len(config.CLASS_NAMES))
        scores = self.model.predict_proba(features.extract(rgb)[None])[0]
        probabilities[self.model.classes_] = scores
        return probabilities

    def predict(self, rgb: np.ndarray) -> Prediction:
        probabilities = self.predict_proba(rgb)
        best = int(np.argmax(probabilities))
        return Prediction(
            label=config.CLASS_NAMES[best],
            confidence=float(probabilities[best]),
            probabilities={n: float(p) for n, p in zip(config.CLASS_NAMES, probabilities)},
        )

    def explain(self, rgb: np.ndarray, label: str):
        """Grad-CAM overlay, or None for classical models."""
        if self.name != "mobilenet_v2":
            return None
        cam = gradcam.grad_cam(self.model, rgb, config.CLASS_NAMES.index(label))
        return gradcam.overlay(rgb, cam)
