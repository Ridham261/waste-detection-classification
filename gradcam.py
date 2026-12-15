"""Grad-CAM: show which image regions raised the score of a class."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .model import preprocess


def grad_cam(model, rgb: np.ndarray, class_index: int) -> np.ndarray:
    """Return a heatmap in [0, 1] with the same height and width as the input."""
    model.eval()
    with torch.enable_grad():
        batch = preprocess(rgb).requires_grad_(True)
        activations = model.features(batch)
        pooled = F.adaptive_avg_pool2d(activations, 1).flatten(1)
        score = model.classifier(pooled)[0, class_index]
        gradients = torch.autograd.grad(score, activations)[0]

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activations).sum(dim=1))[0].detach().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cv2.resize(cam, (rgb.shape[1], rgb.shape[0]))


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1 - alpha, heat, alpha, 0)
