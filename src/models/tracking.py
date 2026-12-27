"""MLflow experiment tracking (local file store under `<repo_root>/mlruns`).

`log_run` is the single entry point: every model logs its params, metrics and
artifact files through it, so all runs land in one experiment with the same
metric names (`val_roc_auc`, `test_pr_auc`, ...).

MLflow 3.x puts the file store in maintenance mode and refuses to open it unless
`MLFLOW_ALLOW_FILE_STORE=true`. This project deliberately uses the file store
(PROJECT_PLAN.md decision log, 2026-07-05), so `log_run` opts in for the current
process. The `mlflow ui` command needs the same variable; see README.
"""

from __future__ import annotations

import os
from pathlib import Path

import mlflow

from .config import MLRUNS_DIR

EXPERIMENT_NAME = "gfn-churn"


def flatten_metrics(metrics: dict, prefix: str = "") -> dict[str, float]:
    """Flatten nested metrics by joining keys with `_`.

    {"val": {"roc_auc": 0.9, "confusion_matrix": {"tp": 5}}}
    -> {"val_roc_auc": 0.9, "val_confusion_matrix_tp": 5.0}
    """
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten_metrics(value, prefix=f"{name}_"))
        else:
            flat[name] = float(value)
    return flat


def use_local_store() -> None:
    """Point MLflow at `<repo_root>/mlruns` and the project experiment."""
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_run(
    model_name: str,
    params: dict,
    metrics: dict,
    artifacts: list[Path],
    tags: dict,
) -> str:
    """Log one finished training run and return its MLflow run ID.

    `metrics` is keyed by split, each value being a `compute_metrics` dict:
    `{"val": {...}, "test": {...}}`.
    """
    # Check first: a missing file would otherwise leave a half-logged run behind.
    missing = [str(p) for p in artifacts if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Artifacts not found: {missing}")

    use_local_store()
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(flatten_metrics(metrics))
        for path in artifacts:
            mlflow.log_artifact(str(path))
    return run.info.run_id
