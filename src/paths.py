"""Repo-wide directory locations, resolved from this file.

Importing these instead of writing `"data/raw"` makes every entry point work from
any working directory (repo root, `notebooks/`, a scheduler, ...).

Exception: `src/feature_engineering/pipeline.py` defaults to the Spark container's
paths and takes `--input-dir/--output-path` to run elsewhere.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
MLRUNS_DIR = REPO_ROOT / "mlruns"
