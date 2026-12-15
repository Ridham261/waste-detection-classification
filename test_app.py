"""Smoke test: the app must start, with or without trained models."""
from streamlit.testing.v1 import AppTest

from waste_ai import config


def test_app_starts(monkeypatch, tmp_path):
    monkeypatch.setattr("waste_ai.analytics.history.__defaults__", (tmp_path / "test.db",))
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value.endswith("Smart Waste Assistant")
