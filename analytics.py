"""Local SQLite log of classifications. Images are never stored."""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config

SCHEMA = """CREATE TABLE IF NOT EXISTS predictions (
    created_at TEXT NOT NULL,
    category TEXT NOT NULL,
    confidence REAL NOT NULL,
    model TEXT NOT NULL,
    source TEXT NOT NULL
)"""


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(SCHEMA)
    return connection


def log(category: str, confidence: float, model: str, source: str, path: Path = config.ANALYTICS_DB):
    with closing(_connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO predictions VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), category, confidence, model, source),
        )


def history(path: Path = config.ANALYTICS_DB) -> pd.DataFrame:
    with closing(_connect(path)) as connection:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY created_at", connection)


def clear(path: Path = config.ANALYTICS_DB):
    with closing(_connect(path)) as connection, connection:
        connection.execute("DELETE FROM predictions")
