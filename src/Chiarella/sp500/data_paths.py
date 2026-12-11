"""Locations of the external datasets used by the S&P 500 experiments."""

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
configured_dir = os.environ.get("CHIARELLA_DATA_DIR")
DATA_DIR = (
    Path(configured_dir).expanduser().resolve()
    if configured_dir
    else REPO_ROOT / "data"
)
