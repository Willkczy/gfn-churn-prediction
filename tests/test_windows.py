"""Window boundaries, and proof that making them a parameter changed nothing by default.

`tests/golden/` holds 72 users of the v2 raw data and what the code produced for them *before*
the windows became a parameter (commit 3c19fde). The users include every persona, users without
sessions in weeks 1-4 or 5-8, and sessions running past the prediction cutoff. The weekly
features need Spark and are compared in tests/test_feature_windows.py.

Data version v3 changed three things in these files on purpose: the raw payments have a
`refund_date`, the eight quality columns leave out sessions still running at the cutoff, and the
splits hold only the 62 users with a session in weeks 7-8. Everything else is as it was.
"""

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataset import pipeline
from src.dataset.labels import compute_churn_labels
from src.windows import DATA_START, DATA_WEEKS, DEFAULT_WINDOWS, Windows

GOLDEN = Path(__file__).parent / "golden"
SPLITS = ("train", "val", "test")


def test_default_dates_are_the_ones_that_used_to_be_hard_coded():
    w = Windows()
    assert w == DEFAULT_WINDOWS
    assert (w.baseline_weeks, w.obs_weeks) == (4, 4)
    assert w.baseline_start == datetime.date(2024, 1, 1)
    assert w.obs_start == datetime.date(2024, 1, 29)
    assert w.obs_end == datetime.date(2024, 2, 26)
    assert w.pred_end == datetime.date(2024, 3, 11)


def test_moving_the_window_moves_every_boundary():
    moved, two_weeks = Windows(obs_start_week=7), datetime.timedelta(weeks=2)
    for name in ("baseline_start", "obs_start", "obs_end", "pred_end"):
        assert getattr(moved, name) - getattr(DEFAULT_WINDOWS, name) == two_weeks
    assert str(moved) == "baseline weeks 3-6, observation 7-10, prediction 11-12"
    assert moved.pred_end == DATA_START + datetime.timedelta(weeks=DATA_WEEKS)
    assert moved.has_labels


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"obs_start_week": 4}, "before week 1"),
        ({"obs_start_week": 10}, "after week 12"),
        ({"obs_weeks": 1}, "at least 2"),
        ({"pred_weeks": 0}, "at least 1"),
    ],
)
def test_impossible_windows_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Windows(**kwargs)


def test_no_labels_when_the_prediction_window_is_not_over():
    """Otherwise everybody without future data would count as churned."""
    windows = Windows(obs_start_week=9)  # observation 9-12, prediction 13-14
    assert not windows.has_labels
    sessions = pd.DataFrame({"user_id": ["a"], "start_time": [pd.Timestamp("2024-03-20")]})
    with pytest.raises(ValueError, match="past the data"):
        compute_churn_labels(pd.DataFrame({"user_id": ["a"]}), sessions, windows)


def test_labels_follow_the_window():
    day = {"week_9": "2024-02-26", "week_10": "2024-03-10", "week_11": "2024-03-11",
           "week_12": "2024-03-24"}
    sessions = pd.DataFrame({"user_id": list(day), "start_time": pd.to_datetime(list(day.values()))})
    churn = {
        start: compute_churn_labels(sessions[["user_id"]], sessions, Windows(obs_start_week=start))[
            "churn"
        ].tolist()
        for start in (5, 7)
    }
    assert churn == {5: [0, 0, 1, 1], 7: [1, 1, 0, 0]}


# --- Same results as before ----------------------------------------------------------------

@pytest.fixture
def processed(tmp_path):
    """A folder to build the dataset in, with the golden weekly features."""
    (tmp_path / "weekly_features.parquet").write_bytes(
        (GOLDEN / "weekly_features.parquet").read_bytes()
    )
    return tmp_path


def _all_splits(folder):
    xgb = pd.concat([pd.read_parquet(folder / f"xgboost_{s}.parquet") for s in SPLITS])
    lstm = {}
    for s in SPLITS:
        with np.load(folder / f"lstm_{s}.npz", allow_pickle=True) as npz:
            for i, user in enumerate(npz["user_ids"]):
                lstm[user] = (npz["X"][i], npz["y"][i])
    return xgb.sort_index(), lstm


def test_default_dataset_is_unchanged(processed):
    pipeline.run(raw_dir=GOLDEN / "raw", processed_dir=processed)
    xgb, lstm = _all_splits(processed)

    # rtol instead of equality only because the last bit of a dot product depends on the CPU.
    expected = pd.read_parquet(GOLDEN / "xgboost.parquet").sort_index()
    pd.testing.assert_frame_equal(xgb, expected, rtol=1e-12, atol=0, check_dtype=False)
    with np.load(GOLDEN / "lstm.npz") as npz:
        assert sorted(lstm) == sorted(npz["user_ids"])
        for user, X, y in zip(npz["user_ids"], npz["X"], npz["y"], strict=True):
            np.testing.assert_array_equal(lstm[user][0], X)
            assert lstm[user][1] == y


def test_default_split_is_unchanged(processed):
    """Another split would put users the saved models were trained on into the test data."""
    pipeline.run(raw_dir=GOLDEN / "raw", processed_dir=processed)
    expected = json.loads((GOLDEN / "split.json").read_text())
    for s, ids in pipeline.load_split_ids(processed).items():
        assert list(ids) == expected[s]
        assert set(pd.read_parquet(processed / f"xgboost_{s}.parquet").index) == set(expected[s])


@pytest.mark.parametrize("lost_from, days", [("2024-02-26", 14), ("2024-03-10", 1)])
def test_raw_data_that_ends_too_early_is_rejected(processed, tmp_path_factory, lost_from, days):
    """The users who only played on the lost days would count as churned."""
    raw = tmp_path_factory.mktemp("raw")
    (raw / "users.parquet").write_bytes((GOLDEN / "raw" / "users.parquet").read_bytes())
    sessions = pd.read_parquet(GOLDEN / "raw" / "session_logs.parquet")
    sessions[sessions["start_time"] < lost_from].to_parquet(raw / "session_logs.parquet")
    with pytest.raises(ValueError, match=f"no sessions on {days} days .* first {lost_from}"):
        pipeline.run(raw_dir=raw, processed_dir=processed)


def test_features_of_another_window_are_rejected(processed):
    with pytest.raises(ValueError, match="built with other windows"):
        pipeline.run(
            raw_dir=GOLDEN / "raw", processed_dir=processed, windows=Windows(obs_start_week=7)
        )


def test_split_from_keeps_every_user_in_their_split(processed, tmp_path_factory):
    pipeline.run(raw_dir=GOLDEN / "raw", processed_dir=processed)
    other = tmp_path_factory.mktemp("other")
    (other / "weekly_features.parquet").write_bytes(
        (processed / "weekly_features.parquet").read_bytes()
    )
    # Move two users, so that a fresh split cannot give the same result.
    ids = pipeline.load_split_ids(processed)
    ids["train"][0], ids["test"][0] = ids["test"][0], ids["train"][0]
    for s in SPLITS:
        with np.load(processed / f"lstm_{s}.npz", allow_pickle=True) as npz:
            saved = dict(npz)
        np.savez(processed / f"lstm_{s}.npz", **saved | {"user_ids": ids[s]})

    pipeline.run(raw_dir=GOLDEN / "raw", processed_dir=other, split_from=processed)
    for s in SPLITS:
        assert list(pipeline.load_split_ids(other)[s]) == list(ids[s])
        assert set(pd.read_parquet(other / f"xgboost_{s}.parquet").index) == set(ids[s])


def test_split_from_another_population_is_rejected(processed, tmp_path_factory):
    pipeline.run(raw_dir=GOLDEN / "raw", processed_dir=processed)
    ids = pipeline.load_split_ids(processed)["train"]
    with np.load(processed / "lstm_train.npz", allow_pickle=True) as npz:
        saved = dict(npz)
    np.savez(processed / "lstm_train.npz", **saved | {"user_ids": ids[1:]})
    with pytest.raises(ValueError, match="same users"):
        pipeline.run(raw_dir=GOLDEN / "raw", processed_dir=processed, split_from=processed)
