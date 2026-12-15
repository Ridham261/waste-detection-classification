"""Train MobileNetV2 with transfer learning (works on CPU or CUDA).

Run from the project root:  python -m scripts.train_mobilenet
Stage 1 trains the new classification head. Stage 2 fine-tunes the upper layers.
The checkpoint with the best validation macro-F1 is kept.
"""
import argparse
import json
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from tqdm import tqdm

from waste_ai import config, data, images
from waste_ai.model import build_model, normalize, save_checkpoint, to_tensor

UNFREEZE_FROM = 14  # model.features has 19 blocks

augment = v2.Compose(
    [
        v2.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.7, 1.0), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(p=0.2),
        v2.RandomRotation(20, fill=255),
        v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
    ]
)


class WasteDataset(Dataset):
    """Keeps resized images in memory (about 500 MB for TrashNet)."""

    def __init__(self, frame, training: bool):
        self.training = training
        self.items = [
            to_tensor(images.resize(images.read_rgb(config.DATASET_DIR / path), config.IMAGE_SIZE))
            for path in tqdm(frame["path"], desc="loading")
        ]
        self.labels = [config.CLASS_NAMES.index(label) for label in frame["label"]]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image = self.items[index]
        if self.training:
            image = augment(image)
        return normalize(image), self.labels[index]


def train_mode(model):
    """Training mode, but BatchNorm layers keep their ImageNet statistics."""
    model.train()
    for module in model.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def evaluate(model, loader, device):
    model.eval()
    truth, predicted = [], []
    with torch.inference_mode():
        for batch, labels in loader:
            predicted.extend(model(batch.to(device)).argmax(1).cpu().tolist())
            truth.extend(labels.tolist())
    # A plain float: torch.load(weights_only=True) rejects NumPy scalars in checkpoints.
    return float(f1_score(truth, predicted, average="macro"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    splits = data.load_splits()
    train_set = WasteDataset(splits[splits["split"] == "train"], training=True)
    val_set = WasteDataset(splits[splits["split"] == "val"], training=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    # Weight rare classes (trash) more heavily.
    counts = np.bincount(train_set.labels, minlength=len(config.CLASS_NAMES))
    weights = torch.tensor(len(train_set) / (len(counts) * counts), dtype=torch.float32)
    loss_function = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.05)

    model = build_model(pretrained=True).to(device)
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    best_score, history = -1.0, []  # -1 so the first epoch always saves a checkpoint
    stages = [("head", args.head_epochs, 1e-3), ("finetune", args.finetune_epochs, 1e-4)]
    for stage, epochs, learning_rate in stages:
        if stage == "finetune":
            # Continue from the best head, not from the last epoch.
            saved = torch.load(config.MODEL_FILES["mobilenet_v2"], weights_only=True)
            model.load_state_dict(saved["state_dict"])
            for parameter in model.features[UNFREEZE_FROM:].parameters():
                parameter.requires_grad = True
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        stale = 0

        for epoch in range(1, epochs + 1):
            train_mode(model)
            total = 0.0
            for batch, labels in tqdm(train_loader, desc=f"{stage} {epoch}/{epochs}", leave=False):
                batch, labels = batch.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = loss_function(model(batch), labels)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(labels)
            scheduler.step()

            score = evaluate(model, val_loader, device)
            loss_value = total / len(train_set)
            history.append({"stage": stage, "epoch": epoch, "loss": loss_value, "val_f1": score})
            print(f"{stage} {epoch}: loss {loss_value:.3f}, validation macro-F1 {score:.3f}")

            if score > best_score:
                best_score, stale = score, 0
                save_checkpoint(model, config.MODEL_FILES["mobilenet_v2"], val_macro_f1=score)
            else:
                stale += 1
                if stale >= args.patience:
                    print("Early stopping.")
                    break

    config.REPORTS_DIR.mkdir(exist_ok=True)
    with open(config.REPORTS_DIR / "mobilenet_history.json", "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    print(f"Best validation macro-F1: {best_score:.3f}")


if __name__ == "__main__":
    main()
