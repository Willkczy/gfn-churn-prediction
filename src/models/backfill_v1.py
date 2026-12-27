"""Log the already-trained XGBoost v1 baseline to MLflow, without retraining.

The v1 model predates MLflow. This reads its saved files under `models/` and logs
them as a run tagged `data_version=v1-easy`, so the pre-hardening baseline stays
comparable after the M4 data regeneration. The notebook now writes `xgboost_v2`, so the
v1 files can no longer be recreated by running it.

Run:
  uv run python -m src.models.backfill_v1
"""

import json

import mlflow

from .config import MODELS_DIR, XGB_PARAMS
from .tracking import log_run, use_local_store

NAME = "xgboost_v1"


def run() -> str:
    use_local_store()
    existing = mlflow.search_runs(
        filter_string="tags.backfilled = 'true'", output_format="list"
    )
    if existing:
        run_id = existing[0].info.run_id
        print(f"{NAME} already backfilled as run {run_id}; nothing logged")
        return run_id

    metrics_path = MODELS_DIR / f"{NAME}_metrics.json"
    saved = json.loads(metrics_path.read_text())
    fit_info = saved["fit_info"]

    run_id = log_run(
        model_name=NAME,
        # Verified: retraining with the current XGB_PARAMS reproduces v1 byte for byte.
        params={
            **XGB_PARAMS,
            "scale_pos_weight": fit_info["scale_pos_weight"],
            "best_iteration": fit_info["best_iteration"],
        },
        metrics={"val": saved["val"], "test": saved["test"]},
        artifacts=[
            MODELS_DIR / f"{NAME}.json",
            metrics_path,
            MODELS_DIR / f"{NAME}_predictions.parquet",
        ],
        tags={"model": saved["model"], "data_version": "v1-easy", "backfilled": "true"},
    )
    print(f"{NAME} backfilled as run {run_id}")
    return run_id


if __name__ == "__main__":
    run()
