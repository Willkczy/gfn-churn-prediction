"""Weighted average of the XGBoost and LSTM scores, and the pre-registered M7 check.

    p = w * p_xgb + (1 - w) * p_lstm

Works on the prediction files both models saved; nothing is retrained. `search_weight`
picks `w` and the threshold on val. Both are then frozen, and `save_artifacts` applies
them to test and writes `models/<name>_metrics.json` and `<name>_predictions.parquet`.

Neither score is a calibrated probability. XGBoost v2 stops after 9 small trees, so its
scores stay closer to the middle than the LSTM's. `w` is therefore the weight in the
formula, not each model's share of the influence.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import ENSEMBLE_WEIGHTS, MIN_RECALL_GAIN, MODELS_DIR, PRECISION_FLOOR
from .evaluate import compute_metrics, recall_at_precision


def load_aligned_predictions(
    xgb_name: str, lstm_name: str, models_dir: Path = MODELS_DIR
) -> pd.DataFrame:
    """Join two saved prediction files on user and split.

    Returns a frame indexed by user_id with columns split, y_true, p_xgb, p_lstm. Raises
    if the files do not cover the same users or disagree on a label.
    """
    keys = ["user_id", "split"]
    xgb, lstm = (
        pd.read_parquet(models_dir / f"{name}_predictions.parquet")
        for name in (xgb_name, lstm_name)
    )
    both = xgb.merge(
        lstm, on=keys, how="outer", suffixes=("_xgb", "_lstm"), validate="1:1", indicator=True
    )
    unmatched = int((both["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(f"{unmatched} rows of {xgb_name} and {lstm_name} have no counterpart")
    if (both["y_true_xgb"] != both["y_true_lstm"]).any():
        raise ValueError(f"{xgb_name} and {lstm_name} disagree on y_true")

    return pd.DataFrame(
        {
            "split": both["split"].to_numpy(),
            "y_true": both["y_true_xgb"].to_numpy().astype(int),
            "p_xgb": both["y_proba_xgb"].to_numpy().astype(np.float64),
            "p_lstm": both["y_proba_lstm"].to_numpy().astype(np.float64),
        },
        index=pd.Index(both["user_id"], name="user_id"),
    )


def blend(p_xgb: np.ndarray, p_lstm: np.ndarray, w: float) -> np.ndarray:
    """`w` is the weight of XGBoost."""
    return w * np.asarray(p_xgb) + (1 - w) * np.asarray(p_lstm)


def search_weight(
    y_val: np.ndarray,
    p_xgb: np.ndarray,
    p_lstm: np.ndarray,
    precision_floor: float = PRECISION_FLOOR,
    weights: Sequence[float] = ENSEMBLE_WEIGHTS,
) -> tuple[float, float, pd.DataFrame]:
    """Pick the weight with the highest `recall_at_precision`. Pass val data only.

    Returns (w, threshold, grid). Weights with equal recall are separated by PR-AUC. The grid
    has one row per weight. It contains both single models if `weights` has 0.0 and 1.0, so on
    the data used for the search the ensemble can never score below either of them.
    """
    rows = []
    for w in weights:
        p = blend(p_xgb, p_lstm, w)
        recall, threshold = recall_at_precision(y_val, p, precision_floor)
        rows.append((w, recall, average_precision_score(y_val, p), threshold))
    grid = pd.DataFrame(rows, columns=["w", "recall", "pr_auc", "threshold"])

    best = grid.sort_values(["recall", "pr_auc"], ascending=False, kind="stable").iloc[0]
    if np.isnan(best["threshold"]):
        raise ValueError(f"No weight reaches precision {precision_floor}")
    return float(best["w"]), float(best["threshold"]), grid


# Smaller than one churner in any dataset, larger than the rounding error of a subtraction:
# 0.58 - 0.56 is 0.0199999..., which must count as 2 percentage points.
_ROUNDING = 1e-9


def check_criterion(
    ensemble_test: dict,
    baseline_test: dict,
    precision_floor: float = PRECISION_FLOOR,
    min_recall_gain: float = MIN_RECALL_GAIN,
) -> dict:
    """The pre-registered M7 criterion, judged on two test `compute_metrics` results.

    "At precision >= 0.75 on the test set (threshold chosen on val), the ensemble's recall must
    exceed XGBoost v2's recall by >= 2 percentage points." Both parts have to hold on test.
    """
    gain = ensemble_test["recall"] - baseline_test["recall"]
    precision_held = ensemble_test["precision"] >= precision_floor
    gain_reached = gain >= min_recall_gain - _ROUNDING
    return {
        "precision_floor": precision_floor,
        "min_recall_gain": min_recall_gain,
        "ensemble_precision": ensemble_test["precision"],
        "baseline_precision": baseline_test["precision"],
        "recall_gain": gain,
        "precision_held": bool(precision_held),
        "recall_gain_reached": bool(gain_reached),
        "met": bool(precision_held and gain_reached),
    }


def save_artifacts(
    predictions: pd.DataFrame,  # from load_aligned_predictions
    w: float,
    threshold: float,
    name: str,
    details: dict | None = None,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """Score val and test at the frozen `w` and `threshold`, then save under `<name>_*`.

    `details` is added to the metrics JSON as it is. Returns {val: {...}, test: {...},
    paths: {...}}.
    """
    out = predictions[["split", "y_true"]].copy()
    out["y_proba"] = blend(predictions["p_xgb"], predictions["p_lstm"], w)
    metrics = {
        split: compute_metrics(
            rows["y_true"].to_numpy(), rows["y_proba"].to_numpy(), threshold=threshold
        )
        for split, rows in out.groupby("split")
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": models_dir / f"{name}_metrics.json",
        "predictions": models_dir / f"{name}_predictions.parquet",
    }
    payload = {
        "model": "ensemble",
        "name": name,
        "w": w,
        "threshold": threshold,
        "val": metrics["val"],
        "test": metrics["test"],
        **(details or {}),
    }
    with open(paths["metrics"], "w") as f:
        json.dump(payload, f, indent=2)
    out.reset_index().to_parquet(paths["predictions"], index=False)

    return {
        "val": metrics["val"],
        "test": metrics["test"],
        "paths": {k: str(p) for k, p in paths.items()},
    }
