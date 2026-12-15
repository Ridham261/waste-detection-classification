"""MobileNetV2 transfer-learning model and its preprocessing."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from torchvision.transforms import v2

from . import config, images

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_model(pretrained: bool, num_classes: int = len(config.CLASS_NAMES)) -> nn.Module:
    weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """RGB uint8 HxWx3 -> uint8 tensor 3xHxW."""
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)


normalize = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])


def preprocess(rgb: np.ndarray) -> torch.Tensor:
    """Inference preprocessing: a normalised 1x3x224x224 batch."""
    return normalize(to_tensor(images.resize(rgb, config.IMAGE_SIZE))).unsqueeze(0)


def save_checkpoint(model: nn.Module, path: Path, **metadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "class_names": config.CLASS_NAMES, **metadata}, path
    )


def load_checkpoint(path: Path) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["class_names"] != config.CLASS_NAMES:
        raise ValueError("Checkpoint classes do not match config.CLASS_NAMES. Retrain the model.")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model
