import json

import numpy as np
import pandas as pd
import pytest

from src.models.ensemble import (
    blend,
    check_criterion,
    load_aligned_predictions,
    save_artifacts,
    search_weight,
)
from src.models.evaluate import recall_at_precision


def _write(folder, name, rows):
    pd.DataFrame(rows, columns=["user_id", "split", "y_true", "y_proba"]).to_parquet(
        folder / f"{name}_predictions.parquet", index=False
    )


XGB_ROWS = [("a", "val", 0, 0.1), ("b", "val", 1, 0.9), ("c", "test", 1, 0.8), ("d", "test", 0, 0.3)]
LSTM_ROWS = [("d", "test", 0.0, 0.4), ("b", "val", 1.0, 0.7), ("c", "test", 1.0, 0.6), ("a", "val", 0.0, 0.2)]


def test_predictions_are_joined_by_user_not_by_row_order(tmp_path):
    _write(tmp_path, "x", XGB_ROWS)
    _write(tmp_path, "l", LSTM_ROWS)

    joined = load_aligned_predictions("x", "l", tmp_path)

    assert joined.loc[["a", "b", "c", "d"], "p_xgb"].tolist() == [0.1, 0.9, 0.8, 0.3]
    assert joined.loc[["a", "b", "c", "d"], "p_lstm"].tolist() == [0.2, 0.7, 0.6, 0.4]
    assert joined.loc[["a", "b", "c", "d"], "split"].tolist() == ["val", "val", "test", "test"]
    assert joined.loc[["a", "b", "c", "d"], "y_true"].tolist() == [0, 1, 1, 0]


@pytest.mark.parametrize(
    ("lstm_rows", "message"),
    [
        (LSTM_ROWS[:-1], "no counterpart"),
        # same user, other split: a leak between val and test
        ([*LSTM_ROWS[:-1], ("a", "test", 0.0, 0.2)], "no counterpart"),
        ([*LSTM_ROWS[:-1], ("a", "val", 1.0, 0.2)], "disagree on y_true"),
    ],
)
def test_mismatched_prediction_files_are_rejected(tmp_path, lstm_rows, message):
    _write(tmp_path, "x", XGB_ROWS)
    _write(tmp_path, "l", lstm_rows)

    with pytest.raises(ValueError, match=message):
        load_aligned_predictions("x", "l", tmp_path)


def test_blend_weight_belongs_to_xgboost():
    p_xgb, p_lstm = np.array([0.2, 0.8]), np.array([0.6, 0.4])

    np.testing.assert_allclose(blend(p_xgb, p_lstm, 0.25), [0.5, 0.5])
    np.testing.assert_array_equal(blend(p_xgb, p_lstm, 1.0), p_xgb)
    np.testing.assert_array_equal(blend(p_xgb, p_lstm, 0.0), p_lstm)


# Each model ranks one non-churner first. Only the average puts both churners on top.
Y = np.array([1, 1, 0, 0])
P_XGB = np.array([0.7, 0.6, 0.9, 0.1])
P_LSTM = np.array([0.6, 0.7, 0.1, 0.9])


def test_search_finds_the_weight_where_combining_helps():
    w, threshold, grid = search_weight(Y, P_XGB, P_LSTM, 1.0, weights=(0.5,))
    assert (w, grid.loc[0, "recall"]) == (0.5, 1.0)

    with pytest.warns(UserWarning, match="No threshold"):  # both ends of the grid fail
        w, threshold, grid = search_weight(Y, P_XGB, P_LSTM, 1.0)

    assert 0.0 < w < 1.0
    recall = grid.set_index("w")["recall"]
    assert recall[w] == 1.0
    assert recall[0.0] == recall[1.0] == 0.0
    flagged = blend(P_XGB, P_LSTM, w) >= threshold
    assert flagged.tolist() == [True, True, False, False]


def test_grid_ends_are_the_single_models():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int)
    p_xgb, p_lstm = 0.4 * y + 0.6 * rng.random(400), 0.5 * y + 0.5 * rng.random(400)

    _, _, grid = search_weight(y, p_xgb, p_lstm, 0.75)

    recall = grid.set_index("w")["recall"]
    assert recall[1.0] == recall_at_precision(y, p_xgb, 0.75)[0]
    assert recall[0.0] == recall_at_precision(y, p_lstm, 0.75)[0]


def test_equal_recall_is_decided_by_pr_auc():
    # Any weight reaches recall 1 at precision 0.5. XGBoost ranks perfectly, the LSTM does not.
    y = np.array([1, 1, 0, 0])
    w, _, grid = search_weight(
        y, np.array([0.9, 0.8, 0.2, 0.1]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5, weights=(0.0, 1.0)
    )

    assert grid["recall"].tolist() == [1.0, 1.0]
    assert w == 1.0


def test_search_fails_if_no_weight_reaches_the_floor():
    y, p = np.array([0, 1, 0]), np.array([0.9, 0.8, 0.1])
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="No weight reaches"):
        search_weight(y, p, p, 0.9)


@pytest.mark.parametrize(
    ("precision", "recall", "held", "gained"),
    [
        (0.76, 0.65, True, True),
        (0.74, 0.90, False, True),  # a large recall gain does not make up for the precision
        (0.76, 0.61, True, False),
        (0.75, 0.65, True, True),  # exactly at the floor counts
    ],
)
def test_criterion_needs_both_parts(precision, recall, held, gained):
    result = check_criterion(
        {"precision": precision, "recall": recall}, {"precision": 0.71, "recall": 0.60}
    )

    assert (result["precision_held"], result["recall_gain_reached"]) == (held, gained)
    assert result["met"] == (held and gained)
    json.dumps(result)


@pytest.mark.parametrize("churners", [100, 1_022, 1_000_000])
def test_a_gain_of_exactly_two_points_counts_and_one_churner_less_does_not(churners):
    for found in range(churners // 50, churners, max(1, churners // 200)):
        baseline = {"precision": 0.8, "recall": (found - churners // 50) / churners}
        exact = {"precision": 0.8, "recall": found / churners}
        one_less = {"precision": 0.8, "recall": (found - 1) / churners}
        gain = (churners // 50) / churners  # 2 points, or the nearest whole number of churners

        assert check_criterion(exact, baseline, min_recall_gain=gain)["met"]
        assert not check_criterion(one_less, baseline, min_recall_gain=gain)["met"]


def test_saved_files_use_the_frozen_weight_and_threshold(tmp_path):
    _write(tmp_path, "x", XGB_ROWS)
    _write(tmp_path, "l", LSTM_ROWS)
    predictions = load_aligned_predictions("x", "l", tmp_path)

    # Averages: a 0.15, b 0.8 (val); c 0.7, d 0.35 (test). 0.75 would be wrong for test.
    result = save_artifacts(predictions, 0.5, 0.75, "demo", {"note": "kept"}, tmp_path)

    assert result["val"]["recall"] == 1.0
    assert result["test"]["recall"] == 0.0
    assert result["test"]["threshold"] == 0.75
    payload = json.loads((tmp_path / "demo_metrics.json").read_text())
    assert (payload["w"], payload["threshold"], payload["note"]) == (0.5, 0.75, "kept")
    assert payload["test"] == result["test"]
    saved = pd.read_parquet(tmp_path / "demo_predictions.parquet")
    assert list(saved.columns) == ["user_id", "split", "y_true", "y_proba"]
    assert saved.set_index("user_id")["y_proba"].to_dict() == pytest.approx(
        {"a": 0.15, "b": 0.8, "c": 0.7, "d": 0.35}
    )
