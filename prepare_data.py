"""Inspect the dataset and write data/splits.csv.

Run from the project root:  python -m scripts.prepare_data
"""
import argparse

import numpy as np
import pandas as pd

from waste_ai import config, data, images, quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-distance", type=int, default=10, help="near-duplicate threshold")
    args = parser.parse_args()

    # Training and evaluation read the same folder (set WASTE_DATASET_DIR to change it).
    frame = data.list_images(config.DATASET_DIR)
    print(f"Found {len(frame)} images in {config.DATASET_DIR}")

    digests, hashes, inspection, readable = [], [], [], []
    for row in frame.itertuples():
        path = config.DATASET_DIR / row.path
        try:
            rgb = images.read_rgb(path)
        except ValueError:
            inspection.append({"path": row.path, "label": row.label, "issue": "unreadable"})
            continue
        readable.append(row.Index)
        digests.append(data.file_digest(path))
        hashes.append(data.difference_hash(rgb))
        for issue in quality.assess(rgb).issues:
            inspection.append({"path": row.path, "label": row.label, "issue": issue})

    frame = frame.loc[readable].reset_index(drop=True)
    frame["group"] = data.group_duplicates(digests, np.array(hashes), args.max_distance)
    frame["split"] = data.stratified_group_split(frame)

    for _, members in frame.groupby("group"):
        if len(members) == 1:
            continue
        issue = "duplicate with conflicting labels" if members["label"].nunique() > 1 else "near-duplicate"
        for row in members.itertuples():
            inspection.append(
                {"path": row.path, "label": row.label, "issue": f"{issue} (group {row.group})"}
            )

    config.DATA_DIR.mkdir(exist_ok=True)
    frame.to_csv(config.SPLITS_CSV, index=False)
    pd.DataFrame(inspection, columns=["path", "label", "issue"]).to_csv(
        config.INSPECTION_CSV, index=False
    )

    print("\nImages per class and split:")
    print(pd.crosstab(frame["label"], frame["split"], margins=True))
    sizes = frame["group"].value_counts()
    print(f"\nDuplicate groups: {(sizes > 1).sum()} (largest has {sizes.max()} images)")
    print(f"Review the flagged images in {config.INSPECTION_CSV}")


if __name__ == "__main__":
    main()
