"""Evaluate every trained model on the held-out test split.

Run from the project root:  python -m scripts.evaluate
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from tqdm import tqdm

from waste_ai import config, data, images
from waste_ai.predict import Classifier, available_models


def main():
    names = available_models()
    if not names:
        raise SystemExit("No trained models in models/. Train them first.")

    splits = data.load_splits()
    test = splits[splits["split"] == "test"]
    truth = list(test["label"])
    config.REPORTS_DIR.mkdir(exist_ok=True)
    summary = []

    for name in names:
        classifier = Classifier(name)
        predicted = [
            classifier.predict(images.read_rgb(config.DATASET_DIR / path)).label
            for path in tqdm(test["path"], desc=name)
        ]
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, labels=config.CLASS_NAMES, average="macro", zero_division=0
        )
        metrics = {
            "model": name,
            "test_images": len(truth),
            "accuracy": accuracy_score(truth, predicted),
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1,
        }
        summary.append(metrics)
        report = classification_report(
            truth, predicted, labels=config.CLASS_NAMES, zero_division=0, output_dict=True
        )
        with open(config.REPORTS_DIR / f"metrics_{name}.json", "w", encoding="utf-8") as handle:
            json.dump({**metrics, "per_class": report}, handle, indent=2, default=float)

        display = ConfusionMatrixDisplay.from_predictions(
            truth, predicted, labels=config.CLASS_NAMES, cmap="Greens", xticks_rotation=45
        )
        display.ax_.set_title(config.MODEL_LABELS[name])
        display.figure_.tight_layout()
        display.figure_.savefig(config.REPORTS_DIR / f"confusion_{name}.png", dpi=150)
        plt.close(display.figure_)

    table = pd.DataFrame(summary)
    table.to_csv(config.REPORTS_DIR / "comparison.csv", index=False)
    print(table.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
