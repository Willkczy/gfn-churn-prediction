"""Repo-wide directory locations, resolved from this file.

Importing these instead of writing `"data/raw"` makes every entry point work from
any working directory (repo root, `notebooks/`, a scheduler, ...).

Exception: `src/feature_engineering/pipeline.py` defaults to the Spark container's
paths and takes `--input-dir/--output-path` to run elsewhere.

The environment variable `GFN_DATA_DIR` replaces `data/` with another folder that has `raw/` and
`processed/`, for example to run the `data` tests on a new build. A relative path is taken from the
working directory. Models and runs stay where they are.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("GFN_DATA_DIR") or REPO_ROOT / "data").absolute()
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = REPO_ROOT / "models"
MLRUNS_DIR = REPO_ROOT / "mlruns"
