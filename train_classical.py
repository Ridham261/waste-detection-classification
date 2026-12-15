"""Train the SVM and Random Forest baselines on HOG + colour features.

Run from the project root:  python -m scripts.train_classical
Hyper-parameters are chosen on the validation split. The test split is not touched.
"""
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from waste_ai import config, data, features, images


def load_features(frame):
    rows = [
        features.extract(images.read_rgb(config.DATASET_DIR / path))
        for path in tqdm(frame["path"], desc="features")
    ]
    labels = np.array([config.CLASS_NAMES.index(label) for label in frame["label"]])
    return np.stack(rows), labels


def candidates():
    seed = config.SEED
    yield "svm", [
        make_pipeline(
            StandardScaler(),
            PCA(n_components=200, random_state=seed),
            SVC(C=c, gamma="scale", class_weight="balanced"),
        )
        for c in (1, 3, 10)
    ]
    yield "random_forest", [
        RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=leaf,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        for leaf in (1, 3)
    ]


def main():
    splits = data.load_splits()
    train_x, train_y = load_features(splits[splits["split"] == "train"])
    val_x, val_y = load_features(splits[splits["split"] == "val"])
    config.MODELS_DIR.mkdir(exist_ok=True)

    for name, options in candidates():
        scored = []
        for option in options:
            option.fit(train_x, train_y)
            score = f1_score(val_y, option.predict(val_x), average="macro")
            scored.append((score, option))
            print(f"{name}: validation macro-F1 {score:.3f}")
        best_score, best = max(scored, key=lambda item: item[0])

        if name == "svm":
            # Platt scaling turns SVM margins into probabilities for the app.
            best = CalibratedClassifierCV(clone(best), ensemble=False, cv=5)
            best.fit(train_x, train_y)

        joblib.dump(best, config.MODEL_FILES[name])
        print(f"Saved {config.MODEL_FILES[name]} (best validation macro-F1 {best_score:.3f})")


if __name__ == "__main__":
    main()
