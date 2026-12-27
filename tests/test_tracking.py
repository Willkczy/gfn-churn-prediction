import json

import mlflow
import numpy as np
import pytest

from src.models import backfill_v1, tracking
from src.models.evaluate import compute_metrics


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Send runs to a temp folder so tests never touch the real mlruns/."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setattr(tracking, "MLRUNS_DIR", tmp_path / "mlruns")
    previous_uri = mlflow.get_tracking_uri()
    yield tmp_path / "mlruns"
    mlflow.set_tracking_uri(previous_uri)


@pytest.fixture
def metrics():
    y_true = np.array([0, 1, 1, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.4, 0.6, 0.8])
    split = compute_metrics(y_true, y_proba, threshold=0.5)
    return {"val": split, "test": split}


def _all_runs():
    return mlflow.search_runs(
        experiment_names=[tracking.EXPERIMENT_NAME], output_format="list"
    )


def test_flatten_metrics_prefixes_split_and_nested_keys():
    nested = {"val": {"roc_auc": 0.9, "confusion_matrix": {"tp": 5}}, "test": {"pr_auc": 0.7}}

    assert tracking.flatten_metrics(nested) == {
        "val_roc_auc": 0.9,
        "val_confusion_matrix_tp": 5.0,
        "test_pr_auc": 0.7,
    }


def test_log_run_stores_params_metrics_artifacts_and_tags(store, metrics, tmp_path):
    artifact = tmp_path / "model.json"
    artifact.write_text("{}")

    run_id = tracking.log_run(
        "demo", {"max_depth": 6}, metrics, [artifact], {"data_version": "v1-easy"}
    )

    run = mlflow.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "demo"
    assert mlflow.get_experiment(run.info.experiment_id).name == "gfn-churn"
    assert run.data.params == {"max_depth": "6"}
    assert run.data.metrics["val_roc_auc"] == pytest.approx(metrics["val"]["roc_auc"])
    assert run.data.metrics["test_confusion_matrix_tp"] == 2
    assert run.data.tags["data_version"] == "v1-easy"
    assert [f.path for f in mlflow.MlflowClient().list_artifacts(run_id)] == ["model.json"]
    assert store.is_dir()


def test_log_run_with_missing_artifact_logs_nothing(store, metrics, tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.json"):
        tracking.log_run("demo", {}, metrics, [tmp_path / "nope.json"], {})

    assert not store.exists()


def test_backfill_v1_logs_saved_numbers_only_once(store, metrics, tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = {
        "model": "xgboost",
        "fit_info": {"best_iteration": 59, "scale_pos_weight": 7.18},
        **metrics,
    }
    (models_dir / "xgboost_v1_metrics.json").write_text(json.dumps(payload))
    (models_dir / "xgboost_v1.json").write_text("{}")
    (models_dir / "xgboost_v1_predictions.parquet").write_bytes(b"")
    monkeypatch.setattr(backfill_v1, "MODELS_DIR", models_dir)

    first = backfill_v1.run()
    second = backfill_v1.run()

    assert first == second
    (run,) = _all_runs()
    assert run.data.tags["data_version"] == "v1-easy"
    assert run.data.params["best_iteration"] == "59"
    assert run.data.metrics["test_recall"] == pytest.approx(metrics["test"]["recall"])
    assert len(mlflow.MlflowClient().list_artifacts(first)) == 3
