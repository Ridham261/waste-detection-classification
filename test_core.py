"""Tests that need no dataset, trained model or download."""
import numpy as np
import pandas as pd

from waste_ai import analytics, config, data, features, quality, recycling
from waste_ai.gradcam import grad_cam, overlay
from waste_ai.model import build_model, preprocess


def noise(height=240, width=320, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


def test_every_class_has_complete_guidance_in_every_profile():
    rules = recycling.load_rules()
    for profile in rules["profiles"]:
        for category in config.CLASS_NAMES:
            advice = recycling.advice(rules, category, profile)
            assert advice["bin"] and advice["steps"] and advice["status"]


def test_duplicates_share_a_group():
    first, other = data.difference_hash(noise(seed=1)), data.difference_hash(noise(seed=2))
    groups = data.group_duplicates(["a", "a", "b"], np.array([first, first, other]))
    assert groups[0] == groups[1] != groups[2]


def test_split_is_stratified_and_keeps_groups_together():
    frame = pd.DataFrame(
        {
            "label": ["glass"] * 100 + ["paper"] * 100,
            "group": [i // 2 for i in range(200)],
        }
    )
    frame["split"] = data.stratified_group_split(frame)
    assert (frame.groupby("group")["split"].nunique() == 1).all()
    counts = pd.crosstab(frame["label"], frame["split"])
    # Groups of two cannot make exactly 15, so val and test get 14 each.
    assert (counts["val"] == 14).all()
    assert (counts["test"] == 14).all()
    assert (counts["train"] == 72).all()


def test_features_have_fixed_length():
    assert features.extract(noise()).shape == features.extract(noise(600, 200)).shape


def test_quality_flags_a_flat_dark_image():
    report = quality.assess(np.zeros((300, 300, 3), dtype=np.uint8))
    assert not report.ok
    assert any("dark" in issue for issue in report.issues)


def test_model_shapes_and_gradcam():
    model = build_model(pretrained=False).eval()
    image = noise()
    assert preprocess(image).shape == (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    cam = grad_cam(model, image, 0)
    assert cam.shape == image.shape[:2]
    assert 0 <= cam.min() and cam.max() <= 1 + 1e-6
    assert overlay(image, cam).shape == image.shape


def test_analytics_round_trip(tmp_path):
    database = tmp_path / "test.db"
    analytics.log("glass", 0.9, "svm", "upload", path=database)
    assert list(analytics.history(database)["category"]) == ["glass"]
    analytics.clear(database)
    assert analytics.history(database).empty
