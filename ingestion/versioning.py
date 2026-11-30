"""
A monotonically increasing "data version" stamp, bumped after every ingestion.

The semantic answer cache stores the data version an answer was produced against and
only serves answers from the current version, so re-ingesting papers or spreadsheets
never returns stale cached answers.
"""
from __future__ import annotations

import time
from pathlib import Path

from config.settings import settings


def current_data_version() -> str:
    path = Path(settings.data_version_path)
    if not path.exists():
        return "0"
    return path.read_text(encoding="utf-8").strip() or "0"


def bump_data_version() -> str:
    version = str(time.time_ns())
    path = Path(settings.data_version_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(version, encoding="utf-8")
    return version
