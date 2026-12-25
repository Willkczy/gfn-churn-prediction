import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.models import lstm_model
from src.models.data_loaders import load_lstm_all
from src.models.lstm_model import (
    ChurnLSTM,
    load_model,
    predict_proba,
    save_artifacts,
    train_lstm,
)

PARAMS = {"hidden_size": 8, "num_layers": 2, "dropout": 0.1, "head_hidden": 4}
TRAIN_PARAMS = {
    "batch_size": 32,
    "max_epochs": 12,
    "learning_rate": 1e-2,
    "weight_decay": 1e-5,
    "lr_scheduler_factor": 0.5,
    "lr_scheduler_patience": 3,
    "early_stopping_patience": 5,
    "grad_clip_norm": 1.0,
}
FEATURES = ["activity", "noise", "large_scale"]


def _write_split(folder, split, n, rng):
    """Churners lose activity from week to week; everyone has the same average activity."""
    y = (np.arange(n) % 4 == 0).astype(np.int64)
    trend = np.where(y == 1, -1.0, 1.0)[:, None] * np.linspace(-1.5, 1.5, 4)
    X = rng.normal(size=(n, 4, len(FEATURES)))
    X[:, :, 0] += trend
    X[:, :, 2] = X[:, :, 2] * 1000 + 5000
    ids = np.array([f"{split}{i:04d}" for i in range(n)], dtype=object)
    np.savez(folder / f"lstm_{split}.npz", X=X, y=y, user_ids=ids, feature_names=FEATURES)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("processed")
    rng = np.random.default_rng(0)
    for split, n in [("train", 320), ("val", 120), ("test", 80)]:
        _write_split(folder, split, n, rng)
    return load_lstm_all(folder)


@pytest.fixture(scope="module")
def trained(data):
    return train_lstm(data, PARAMS, TRAIN_PARAMS, seed=0)


def _predictions(model, split):
    return pd.Series(split["y"], index=split["user_ids"]), predict_proba(model, split["X"])


def test_forward_returns_one_logit_per_user_and_reads_every_week():
    torch.manual_seed(0)
    model = ChurnLSTM(n_features=3, **PARAMS).eval()
    x = torch.randn(5, 4, 3)

    logits = model(x)

    assert logits.shape == (5,)
    for week in range(4):
        changed = x.clone()
        changed[:, week] += 1.0
        assert not torch.allclose(model(changed), logits), f"week {week + 1} is ignored"


def test_learns_a_signal_that_only_exists_in_the_order_of_weeks(trained):
    _, info = trained
    assert info["val_metrics"]["roc_auc"] > 0.95


def test_returned_model_is_the_best_epoch_not_the_last(trained):
    _, info = trained
    curve = [h["val_pr_auc"] for h in info["history"]]
    assert info["best_epoch"] == int(np.argmax(curve)) + 1
    assert info["val_metrics"]["pr_auc"] == pytest.approx(max(curve), abs=1e-6)


def test_early_stopping_waits_for_patience_and_restores_the_best_epoch(data, monkeypatch):
    # Best at epoch 2, then no improvement (a tie does not count): 2 + patience 3 = 5 epochs.
    scores = iter([0.5, 0.8, 0.7, 0.8, 0.6, 0.9, 0.9])
    snapshots = []

    def scripted(y_true, y_score):
        snapshots.append(np.array(y_score))
        return next(scores)

    monkeypatch.setattr(lstm_model, "average_precision_score", scripted)
    model, info = train_lstm(data, PARAMS, {**TRAIN_PARAMS, "early_stopping_patience": 3}, seed=0)

    assert (info["best_epoch"], info["epochs_run"]) == (2, 5)
    expected = 1 / (1 + np.exp(-snapshots[1]))
    np.testing.assert_allclose(predict_proba(model, data["val"]["X"]), expected, atol=1e-6)


def test_same_seed_repeats_and_other_seed_differs(data, trained):
    model, info = trained
    again, info_again = train_lstm(data, PARAMS, TRAIN_PARAMS, seed=0)
    other, _ = train_lstm(data, PARAMS, TRAIN_PARAMS, seed=1)

    X_val = data["val"]["X"]
    assert info_again == info
    np.testing.assert_array_equal(predict_proba(again, X_val), predict_proba(model, X_val))
    assert not np.array_equal(predict_proba(other, X_val), predict_proba(model, X_val))


def test_training_never_reads_the_test_split(data):
    train_lstm({k: v for k, v in data.items() if k != "test"}, PARAMS, TRAIN_PARAMS, seed=0)


def test_saved_model_and_scaler_reproduce_the_predictions(data, trained, tmp_path):
    model, info = trained
    val, test = _predictions(model, data["val"]), _predictions(model, data["test"])
    result = save_artifacts(
        model, data["scaler"], data["feature_names"], "demo", val, test, info, PARAMS, tmp_path
    )

    assert {p.name for p in tmp_path.iterdir()} == {
        "demo.pt", "demo_scaler.joblib", "demo_metrics.json", "demo_predictions.parquet",
    }
    loaded, scaler = load_model("demo", tmp_path)
    raw = data["scaler"].inverse_transform(data["test"]["X"].reshape(-1, 3))
    rescaled = scaler.transform(raw).reshape(-1, 4, 3).astype(np.float32)
    np.testing.assert_allclose(predict_proba(loaded, rescaled), test[1], atol=1e-5)

    preds = pd.read_parquet(tmp_path / "demo_predictions.parquet")
    assert list(preds.columns) == ["user_id", "split", "y_true", "y_proba"]
    saved_test = preds[preds["split"] == "test"]
    assert saved_test["user_id"].tolist() == list(data["test"]["user_ids"])
    np.testing.assert_array_equal(saved_test["y_proba"], test[1])

    payload = json.loads((tmp_path / "demo_metrics.json").read_text())
    assert payload["feature_names"] == FEATURES
    assert payload["test"] == result["test"]


def test_threshold_is_chosen_on_val_and_frozen_on_test(data, trained, tmp_path):
    model, info = trained
    y_val = pd.Series([0, 0, 1, 1], index=list("abcd"))
    y_test = pd.Series([0, 0, 1, 1], index=list("efgh"))
    # Val separates at 0.6-0.8, test at 0.1-0.2. The val threshold misses every test churner.
    result = save_artifacts(
        model, data["scaler"], data["feature_names"], "demo",
        (y_val, np.array([0.1, 0.6, 0.8, 0.9])), (y_test, np.array([0.05, 0.1, 0.2, 0.3])),
        info, PARAMS, tmp_path,
    )

    assert result["test"]["threshold"] == result["val"]["threshold"] > 0.6
    assert result["val"]["recall"] == 1.0
    assert result["test"]["recall"] == 0.0
