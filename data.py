"""Dataset discovery, duplicate grouping and leakage-safe stratified splitting."""
import hashlib
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config

HASH_SIZE = 16  # 256-bit difference hash


def list_images(dataset_dir: Path) -> pd.DataFrame:
    rows = []
    for label in config.CLASS_NAMES:
        folder = dataset_dir / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in config.IMAGE_EXTENSIONS:
                rows.append({"path": path.relative_to(dataset_dir).as_posix(), "label": label})
    if not rows:
        raise FileNotFoundError(f"No images found under {dataset_dir}")
    return pd.DataFrame(rows)


def difference_hash(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_duplicates(digests: list, hashes: np.ndarray, max_distance: int = 10) -> list:
    """Return a group id per image. Exact copies and near-copies share an id."""
    count = len(digests)
    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)

    first_seen = {}
    for i, digest in enumerate(digests):
        if digest in first_seen:
            union(i, first_seen[digest])
        else:
            first_seen[digest] = i

    for i in range(count - 1):
        distances = np.count_nonzero(hashes[i + 1 :] != hashes[i], axis=1)
        for offset in np.flatnonzero(distances <= max_distance):
            union(i, i + 1 + int(offset))

    return [find(i) for i in range(count)]


def stratified_group_split(
    frame: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = config.SEED,
) -> pd.Series:
    """Assign train/val/test per duplicate group, keeping class proportions."""
    groups = {}
    for index, row in frame.iterrows():
        groups.setdefault(row["group"], []).append(index)

    by_label = {}
    for members in groups.values():
        majority = Counter(frame.loc[members, "label"]).most_common(1)[0][0]
        by_label.setdefault(majority, []).append(members)

    split = pd.Series("train", index=frame.index)
    rng = random.Random(seed)
    for label in sorted(by_label):
        label_groups = by_label[label]
        rng.shuffle(label_groups)
        total = sum(len(members) for members in label_groups)
        targets = {"test": round(total * test_fraction), "val": round(total * val_fraction)}
        filled = {"test": 0, "val": 0}
        for members in label_groups:
            for name in ("test", "val"):
                if filled[name] + len(members) <= targets[name]:
                    split.loc[members] = name
                    filled[name] += len(members)
                    break
    return split


def load_splits() -> pd.DataFrame:
    if not config.SPLITS_CSV.exists():
        raise FileNotFoundError("data/splits.csv not found. Run: python -m scripts.prepare_data")
    return pd.read_csv(config.SPLITS_CSV)
