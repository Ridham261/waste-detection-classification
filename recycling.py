"""Disposal guidance loaded from config/recycling_rules.json."""
import json
from pathlib import Path

from . import config

RECYCLABILITY = {
    "yes": "Recyclable",
    "conditional": "Recyclable if accepted locally",
    "no": "Usually not recyclable",
}


def load_rules(path: Path = config.RULES_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def profiles(rules: dict) -> dict:
    return {key: value["name"] for key, value in rules["profiles"].items()}


def advice(rules: dict, category: str, profile: str = "default") -> dict:
    """Default guidance for a category, updated with the local profile's overrides."""
    base = dict(rules["categories"][category])
    base.update(rules["profiles"][profile].get("overrides", {}).get(category, {}))
    base["status"] = RECYCLABILITY[base["recyclable"]]
    return base
