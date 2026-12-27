"""The drift report has to notice a change and stay silent without one."""

import numpy as np
import pandas as pd
import pytest

from src.dataset.aggregation import EXTRA_LAST_COLS, LAST_COLS, MEAN_COLS, STATIC_COLS
from src.monitoring import drift_report, drift_study
from src.monitoring.drift_report import add_missing_columns, compare, flat_features, main


@pytest.fixture
def features():
    rng = np.random.default_rng(0)
    n = 4_000
    frame = pd.DataFrame(
        {
            "weekly_session_count": rng.poisson(6, n).astype(float),
            "tier": rng.integers(0, 3, n),
            **{c: rng.normal(40, 10, n) for c in drift_study.QUALITY_COLS},
        },
        index=pd.Index([f"U{i}" for i in range(n)], name="user_id"),
    )
    frame.loc[rng.random(n) < 0.1, drift_study.QUALITY_COLS] = np.nan
    return frame


def _drifted(reference, current):
    table = compare(reference, current)
    return set(table.loc[table["drifted"], "column"])


@pytest.mark.parametrize("seed", range(3))
def test_two_halves_of_the_same_users_do_not_drift(features, seed):
    assert _drifted(*drift_study.halves(features, seed)) == set()


def test_a_change_in_one_feature_is_reported_for_that_feature_only(features):
    first, second = drift_study.halves(features, 0)
    assert _drifted(first, drift_study.raise_latency(second, 1.3)) == {"avg_latency"}


def test_missing_data_is_noticed_although_evidently_ignores_it(features):
    first, second = drift_study.halves(features, 0)
    lost = drift_study.lose_quality_data(second, 0.2)
    assert _drifted(first, lost) == {"avg_latency is missing"}


def test_columns_missing_for_the_same_users_share_one_indicator():
    a = pd.DataFrame({"x": [1, np.nan], "y": [2, np.nan], "z": [np.nan, 3.0], "full": [1, 2]})
    ref, cur = add_missing_columns(a, a)
    assert [c for c in ref if c.endswith(" is missing")] == ["x is missing", "z is missing"]
    assert ref["x is missing"].tolist() == cur["x is missing"].tolist() == [0, 1]
    assert "x is missing" not in a  # the caller's frame is untouched


def test_too_few_users_are_rejected(features):
    """Evidently would return p-values, for which a high score means *no* drift."""
    with pytest.raises(ValueError, match="1,001 users"):
        compare(features, features.head(1_000))


def _with_rare_column(features):
    full = features.assign(rare=features["weekly_session_count"])
    sparse = full.copy()
    sparse.iloc[500:, sparse.columns.get_loc("rare")] = np.nan
    return full, sparse


@pytest.mark.parametrize("current_is_sparse_too", [True, False])
def test_a_reference_column_with_too_few_values_is_rejected(features, current_is_sparse_too):
    """Evidently picks its test per column, from the reference values that are not missing.

    4,000 users are enough, but a column with 500 values gets a p-value, where a high score means
    *no* drift. Unchanged data was reported as drifted, and a real change was not.
    """
    full, sparse = _with_rare_column(features)
    with pytest.raises(ValueError, match="rare"):
        compare(sparse, sparse if current_is_sparse_too else full)


def test_values_lost_in_the_current_window_are_still_reported(features):
    """Only the reference decides the method. Data that got lost must not become an error."""
    full, sparse = _with_rare_column(features)
    assert "rare is missing" in _drifted(full, sparse)


def test_different_columns_are_rejected(features):
    with pytest.raises(ValueError, match="different columns"):
        compare(features, features.drop(columns="tier"))


def _weekly(scale_by_user, weeks=4):
    """Weekly features of any users; every value is the user's scale times the week."""
    rows = [
        {"user_id": user, "week_num": week}
        | dict.fromkeys([*MEAN_COLS, *LAST_COLS, *EXTRA_LAST_COLS, *STATIC_COLS], scale * week)
        for user, scale in scale_by_user.items()
        for week in range(1, weeks + 1)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def two_windows(tmp_path):
    """Weekly features of 1,200 users: one 4-week window and a 2-week window with fewer sessions."""
    weekly = _weekly({f"u{i}": 1.0 + i % 5 for i in range(1_200)})
    paths = {"four": tmp_path / "four.parquet", "two": tmp_path / "two.parquet",
             "fewer": tmp_path / "fewer.parquet"}
    weekly.to_parquet(paths["four"])
    two = weekly[weekly["week_num"] <= 2]
    two.to_parquet(paths["two"])
    two.assign(weekly_session_count=two["weekly_session_count"] * 0.2).to_parquet(paths["fewer"])
    return {k: str(v) for k, v in paths.items()}


def test_windows_of_different_length_are_refused(two_windows, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--reference", two_windows["four"], "--current", two_windows["two"]])
    assert exc.value.code == 2
    assert "4 and 2 weeks" in capsys.readouterr().err


def test_exit_code_and_html_report(two_windows, tmp_path, capsys):
    html = tmp_path / "out" / "report.html"

    def run(current):
        return main(["--reference", two_windows["two"], "--current", two_windows[current],
                     "--output", str(html)])

    assert run("two") == 0
    assert run("fewer") == 1
    assert "weekly_session_count" in capsys.readouterr().out
    assert "weekly_session_count" in html.read_text()


def test_active_only_drops_users_without_sessions():
    weekly = _weekly({"plays": 3.0, "left": 1.0})
    weekly.loc[weekly["user_id"] == "left", "weekly_session_count"] = 0
    assert list(flat_features(weekly).index) == ["left", "plays"]
    assert list(flat_features(weekly, active_only=True).index) == ["plays"]


def test_an_unknown_evidently_result_is_an_error(features, monkeypatch):
    """After an update that renames the metrics, an empty table would look like "no drift"."""
    class Empty:
        def run(self, **_):
            return self

        def dict(self):
            return {"metrics": [{"config": {"type": "renamed"}, "value": 0}]}

    monkeypatch.setattr(drift_report, "Report", lambda _: Empty())
    with pytest.raises(RuntimeError, match="every column"):
        compare(features, features)
