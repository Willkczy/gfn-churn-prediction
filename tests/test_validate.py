"""Checks in src.dataset.validate, on a small synthetic dataset.

The point is to prove the checks can fail: each case breaks one thing and expects
the matching check to report it.
"""

import dataclasses
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data_generation.generate_payments import generate_payments
from src.dataset.aggregation import (
    LAST_COLS,
    MEAN_COLS,
    STATIC_COLS,
    aggregate_xgboost,
    reshape_lstm,
)
from src.dataset.validate import CHECKS, SPLITS, Datasets, main, run_checks
from src.paths import REPO_ROOT

# Sessions per week for weeks 1-4, and users of that persona in each split.
PERSONAS = {
    "hardcore": ([14, 14, 14, 14], 2),
    "regular": ([6, 6, 6, 6], 4),
    "casual": ([2, 2, 2, 2], 2),
    "about_to_churn": ([5, 4, 3, 1], 2),
}
QUALITY_COLS = [
    "avg_latency", "avg_fps", "frame_drop_rate", "disconnect_rate", "avg_bitrate",
    "avg_jitter", "packet_loss_avg", "crash_exit_ratio",
]
GAME_COLS = ["unique_games_played", "top_game_concentration", "genre_entropy"]
STOPPED = "stopped_casual_0"  # no session in the two weeks before the cutoff: not predicted
STILL_RUNNING = "val_about_to_churn_0"  # the only session of week 4 runs past the cutoff


def _user_weeks(user_id: str, persona: str) -> list[dict]:
    sessions = list(PERSONAS[persona][0])
    if user_id == "train_casual_0":
        sessions[1] = 0  # one zero-session week, so the null checks have a real case
    if user_id == STOPPED:
        sessions[2:] = [0, 0]
    rows = []
    for week, n in enumerate(sessions, start=1):
        row = {"user_id": user_id, "week_num": week}
        row |= dict.fromkeys(MEAN_COLS + LAST_COLS + STATIC_COLS, 0.5)
        row |= {
            "weekly_session_count": n,
            "weekly_session_count_norm": n / 6,  # 6 = median, the regular users
            "total_playtime_min": n * 60.0,
            "total_playtime_min_norm": n / 6,
            "session_count_vs_baseline": n / sessions[0],
            "playtime_vs_baseline": n / sessions[0],
            "longest_inactive_days": 7 - min(n, 7),
            "unique_games_played": n,
            "genre_entropy": n / 10,
            "top_game_concentration": 1 / max(n, 1),
            "current_tier_numeric": int(persona == "hardcore"),
            "total_spend_last_4w": 20.0 * (persona == "hardcore"),
            "has_downgraded": int(persona == "about_to_churn"),
        }
        if week == 1:
            row |= {"session_count_wow_change": np.nan, "playtime_wow_change": np.nan}
        if n == 0:
            row |= dict.fromkeys(QUALITY_COLS + GAME_COLS, np.nan)
        if user_id == STILL_RUNNING and week == 4:
            row |= dict.fromkeys(QUALITY_COLS, np.nan)
        rows.append(row)
    return rows


def _raw_sessions(weekly: pd.DataFrame, playing: pd.Series) -> pd.DataFrame:
    """As many sessions as `weekly` says, and one a day in weeks 9-10 for the users in `playing`."""
    starts = [
        (row.user_id, pd.Timestamp("2024-01-29") + pd.Timedelta(weeks=row.week_num - 1, hours=11 * i))
        for row in weekly.itertuples()
        for i in range(row.weekly_session_count)
    ]
    # Every day of the prediction window, 2024-02-26 to 03-10.
    starts += [(u, day) for u in playing for day in pd.date_range("2024-02-26 20:00", periods=14)]
    sessions = pd.DataFrame(starts, columns=["user_id", "start_time"])
    sessions["end_time"] = sessions["start_time"] + pd.Timedelta(hours=1)
    last = sessions.index[sessions["user_id"] == STILL_RUNNING].max()
    sessions.loc[last, ["start_time", "end_time"]] = [
        pd.Timestamp("2024-02-25 23:00"), pd.Timestamp("2024-02-26 02:00")
    ]
    return sessions


def _raw_events(users: pd.DataFrame) -> pd.DataFrame:
    """The longest possible history for the first user, a renewal for the second."""
    first, second = users["user_id"].iloc[:2]
    return pd.DataFrame(
        [
            ("SE000001", first, "2024-02-15", "renew", "priority", "priority"),
            ("SE000002", first, "2024-02-15", "upgrade", "priority", "ultimate"),
            ("SE000003", first, "2024-02-16", "downgrade", "ultimate", "free"),
            ("SE000004", first, "2024-02-27", "cancel", "free", None),
            ("SE000005", second, "2024-01-05", "renew", "priority", "priority"),
        ],
        columns=["event_id", "user_id", "event_date", "event_type", "from_tier", "to_tier"],
    )


def _raw_payments(users: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": users["user_id"].iloc[:4],
            "payment_date": pd.Timestamp("2024-02-20"),
            "status": ["success", "failed", "refunded", "refunded"],
            "refund_date": pd.to_datetime([None, None, "2024-02-21", "2024-03-05"]),
        }
    )


@pytest.fixture
def data() -> Datasets:
    users = pd.DataFrame(
        [
            {"user_id": f"{split}_{persona}_{i}", "persona": persona}
            for split in SPLITS
            for persona, (_, n_users) in PERSONAS.items()
            for i in range(n_users)
        ]
        + [{"user_id": STOPPED, "persona": "casual"}]
    ).assign(subscription_tier="priority")
    weekly = pd.DataFrame(
        [row for u in users.itertuples() for row in _user_weeks(u.user_id, u.persona)]
    )
    labels = users[["user_id"]].assign(churn=(users["persona"] == "about_to_churn").astype(int))
    xgb = aggregate_xgboost(weekly, labels)
    X, y, ids, names = reshape_lstm(weekly, labels)
    in_split = {s: np.array([u.startswith(s) for u in ids]) for s in SPLITS}
    return Datasets(
        users=users,
        weekly=weekly,
        xgb={s: xgb[xgb.index.str.startswith(s)].copy() for s in SPLITS},
        lstm={
            s: {"X": X[m], "y": y[m], "user_ids": ids[m], "feature_names": np.array(names)}
            for s, m in in_split.items()
        },
        sessions=_raw_sessions(weekly, users.loc[labels["churn"] == 0, "user_id"]),
        events=_raw_events(users),
        payments=_raw_payments(users),
    )


def test_valid_data_passes_every_check(data):
    assert run_checks(data) == {}


def _set_weekly(column, value, where=lambda w: w.index == 0):
    """Return a function that overwrites weekly cells (default: the first row)."""
    def breaks(d):
        d.weekly[column] = d.weekly[column].mask(where(d.weekly), value)
    return breaks


def _persona_rows(persona):
    return lambda w: w["user_id"].str.contains(persona)


def _add_duplicate_week(d):
    d.weekly.loc[1, "week_num"] = 1


def _add_persona_feature(d):
    for s in SPLITS:
        d.xgb[s]["persona"] = "regular"


def _move_user_to_two_splits(d):
    d.xgb["val"] = pd.concat([d.xgb["val"], d.xgb["train"].iloc[:1]])


def _flip_lstm_label(d):
    d.lstm["test"]["y"][0] = 1 - d.lstm["test"]["y"][0]


def _swap_two_labels_in_both_formats(d):
    """The churn rate stays the same and the two formats agree with each other."""
    churn, lstm = d.xgb["test"]["churn"], d.lstm["test"]
    for user in (churn.idxmax(), churn.idxmin()):
        d.xgb["test"].loc[user, "churn"] = 1 - churn[user]
        lstm["y"][lstm["user_ids"] == user] = d.xgb["test"].loc[user, "churn"]


def _lose_the_last_day_of_sessions(d):
    d.sessions.drop(d.sessions.index[d.sessions["start_time"] >= "2024-03-10"], inplace=True)


def _put_nan_in_lstm(d):
    d.lstm["train"]["X"][0, 0, 0] = np.nan


def _unbalance_val(d):
    d.xgb["val"]["churn"] = 1


def _churn_hardcore_users(d):
    d.xgb["train"].loc[d.xgb["train"].index.str.contains("hardcore"), "churn"] = 1


def _drop_lstm_user(d):
    d.lstm["train"] = {
        k: v if k == "feature_names" else v[1:] for k, v in d.lstm["train"].items()
    }


def _drop_xgb_column(d):
    d.xgb["test"] = d.xgb["test"].drop(columns="avg_fps")


def _churners_stay_active(d):
    d.xgb["train"]["weekly_session_count_last"] = 6


def _overlap_two_sessions(d):
    d.sessions.loc[0, "end_time"] = d.sessions.loc[1, "start_time"] + pd.Timedelta(minutes=1)


def _set_event(event_id, column, value):
    def breaks(d):
        d.events.loc[d.events["event_id"] == event_id, column] = value
    return breaks


def _set_payment(status, column, value):
    def breaks(d):
        d.payments.loc[d.payments["status"] == status, column] = value
    return breaks


BREAKAGES = {
    "raw_sessions_do_not_overlap": _overlap_two_sessions,
    "raw_subscription_events_in_possible_order": _set_event("SE000003", "from_tier", "priority"),
    "raw_refund_dates_match_status": _set_payment("refunded", "refund_date", pd.NaT),
    "weekly_covers_all_users": lambda d: d.weekly.drop(index=0, inplace=True),
    "weekly_has_no_duplicates": _add_duplicate_week,
    "weekly_weeks_are_uniform": _add_duplicate_week,
    "weekly_filled_columns_have_no_nulls": _set_weekly("session_regularity", np.nan),
    "weekly_wow_change_null_in_week_1": _set_weekly("playtime_wow_change", 0.1),
    "weekly_streaming_nulls_match_inactive_weeks": _set_weekly("avg_fps", np.nan),
    "weekly_game_nulls_match_inactive_weeks": _set_weekly("genre_entropy", np.nan),
    "weekly_inactive_days_match_inactive_weeks": _set_weekly(
        "longest_inactive_days", 0, lambda w: w["weekly_session_count"] == 0
    ),
    "weekly_ratios_between_0_and_1": _set_weekly("weekend_ratio", 1.01),
    "weekly_values_non_negative": _set_weekly("refund_count", -1),
    "weekly_normalized_median_near_1": _set_weekly(
        "total_playtime_min_norm", 2.0, _persona_rows("regular")
    ),
    "persona_session_ordering": _set_weekly("weekly_session_count", 20, _persona_rows("casual")),
    "persona_engagement_decay": _set_weekly(
        "longest_inactive_days", 7, _persona_rows("hardcore")
    ),
    "persona_game_diversity": _set_weekly("genre_entropy", 0.0, _persona_rows("hardcore")),
    "persona_subscription_and_payment": _set_weekly(
        "has_downgraded", 0, _persona_rows("about_to_churn")
    ),
    "churner_activity_declines": _set_weekly(
        "weekly_session_count_norm", 0.8, _persona_rows("about_to_churn")
    ),
    "hardcore_activity_is_stable": _set_weekly(
        "weekly_session_count_norm",
        1.0,
        lambda w: _persona_rows("hardcore")(w) & (w["week_num"] == 4),
    ),
    "splits_have_all_rows": _drop_lstm_user,
    "splits_disjoint_and_exhaustive": _move_user_to_two_splits,
    "splits_same_users_in_both_formats": _drop_lstm_user,
    "splits_same_schema": _drop_xgb_column,
    "labels_stratified": _unbalance_val,
    "labels_match_between_formats": _flip_lstm_label,
    "raw_sessions_cover_prediction_window": _lose_the_last_day_of_sessions,
    "labels_match_raw_sessions": _swap_two_labels_in_both_formats,
    "labels_match_persona_design": _churn_hardcore_users,
    "features_have_no_leakage": _add_persona_feature,
    "lstm_has_no_nan": _put_nan_in_lstm,
    "churners_have_fewer_last_week_sessions": _churners_stay_active,
}


def test_every_check_has_a_breakage_case():
    assert set(BREAKAGES) == set(CHECKS)


@pytest.mark.parametrize("name", BREAKAGES)
def test_broken_data_is_reported(data, name):
    BREAKAGES[name](data)
    assert name in run_checks(data)


@pytest.mark.parametrize(
    "event_id, column, value, reason",
    [
        ("SE000005", "from_tier", "free", "do not start from the tier before them"),
        ("SE000002", "from_tier", "free", "do not start from the tier before them"),
        ("SE000004", "from_tier", "ultimate", "do not start from the tier before them"),
        ("SE000005", "user_id", "nobody", "do not start from the tier before them"),
        ("SE000005", "to_tier", "free", "tiers that do not fit their kind"),
        ("SE000002", "to_tier", "free", "tiers that do not fit their kind"),
        ("SE000003", "to_tier", "ultimate", "tiers that do not fit their kind"),
        ("SE000004", "to_tier", "free", "tiers that do not fit their kind"),
        ("SE000005", "to_tier", None, "tiers that do not fit their kind"),
        ("SE000005", "event_type", "pause", "tiers that do not fit their kind"),
        ("SE000003", "event_date", "2024-02-11", "outside the days for their kind"),
        ("SE000004", "event_date", "2024-02-25", "outside the days for their kind"),
        ("SE000004", "event_date", "2024-03-25", "outside the days for their kind"),
        ("SE000005", "event_date", "2023-12-31", "outside the days for their kind"),
        ("SE000001", "event_date", None, "have no date"),
        ("SE000004", "event_date", None, "have no date"),
        ("SE000003", "event_type", "upgrade", "of a kind the user already had"),
        ("SE000004", "event_date", "2024-02-16", "on or after the day of a cancel"),
        ("SE000004", "event_date", "2024-02-01", "on or after the day of a cancel"),
        ("SE000003", "event_date", "2024-02-15", "not later than the upgrade"),
        ("SE000001", "event_id", "SE000009", "renewals after another event of the same day"),
    ],
)
def test_each_rule_for_subscription_events(data, event_id, column, value, reason):
    _set_event(event_id, column, value)(data)
    assert reason in run_checks(data)["raw_subscription_events_in_possible_order"]


def _event_failure(data, *rows):
    """What the check says about these events of the first user, who starts as `priority`."""
    user = data.users["user_id"].iloc[0]
    events = pd.DataFrame(
        [(f"SE{i:06d}", user, *row) for i, row in enumerate(rows, start=1)],
        columns=data.events.columns,
    )
    name = "raw_subscription_events_in_possible_order"
    return run_checks(dataclasses.replace(data, events=events)).get(name, "")


@pytest.mark.parametrize("second", ["2024-03-01", "2024-03-02"])
def test_a_cancel_is_the_last_event_even_before_another_cancel(data, second):
    reason = _event_failure(
        data,
        ("2024-03-01", "cancel", "priority", None), (second, "cancel", "priority", None),
    )
    assert "1 events are on or after the day of a cancel" in reason


@pytest.mark.parametrize("day, possible", [("2024-01-01", False), ("2024-02-11", False), ("2024-02-12", True)])
def test_a_downgrade_is_in_the_second_half(data, day, possible):
    reason = _event_failure(
        data, (day, "downgrade", "priority", "free"), ("2024-03-01", "cancel", "free", None)
    )
    assert reason == ("" if possible else "1 events are outside the days for their kind")


def test_an_undated_cancel_is_reported(data):
    """Every comparison with a missing date is False, so it needs a rule of its own."""
    reason = _event_failure(
        data, ("2024-03-01", "renew", "priority", "priority"), (None, "cancel", "priority", None)
    )
    assert reason == "1 events have no date"


@pytest.mark.parametrize("column", ["start_time", "end_time"])
def test_an_undated_session_is_reported(data, column):
    data.sessions.loc[0, column] = pd.NaT
    assert "1 sessions without" in run_checks(data)["raw_sessions_do_not_overlap"]


def test_an_undated_payment_is_reported(data):
    """Otherwise a success with a refund_date would pass: the days between the two are missing."""
    _set_payment("success", "refund_date", pd.Timestamp("2024-02-22"))(data)
    _set_payment("success", "payment_date", pd.NaT)(data)
    assert "without payment_date" in run_checks(data)["raw_refund_dates_match_status"]


@pytest.mark.parametrize("n_users, any_refund", [(1, False), (300, True)])
def test_refund_date_has_the_type_of_payment_date(data, tmp_path, n_users, any_refund):
    """Also if nobody got a refund. From the generator through the file to the check."""
    users = pd.DataFrame({
        "user_id": [f"u{i}" for i in range(n_users)], "subscription_tier": "priority",
        "persona": "regular",
    })
    payments = generate_payments(users, seed=7)
    assert (payments["status"] == "refunded").any() == any_refund

    payments.to_parquet(tmp_path / "payments.parquet", index=False)
    schema = pq.read_schema(tmp_path / "payments.parquet")
    assert schema.field("refund_date").type == schema.field("payment_date").type == pa.date32()
    read = dataclasses.replace(data, payments=pd.read_parquet(tmp_path / "payments.parquet"))
    assert "raw_refund_dates_match_status" not in run_checks(read)


@pytest.mark.parametrize(
    "status, value, reason",
    [
        ("success", pd.Timestamp("2024-02-22"), "does not match the status"),
        ("refunded", pd.Timestamp("2024-02-20"), "not 1 to 14 days"),
        ("refunded", pd.Timestamp("2024-03-06"), "not 1 to 14 days"),
    ],
)
def test_each_rule_for_refund_dates(data, status, value, reason):
    _set_payment(status, "refund_date", value)(data)
    assert reason in run_checks(data)["raw_refund_dates_match_status"]


def test_payments_from_before_v3_fail_the_check_and_do_not_crash(data):
    old = dataclasses.replace(data, payments=data.payments.drop(columns="refund_date"))
    failures = run_checks(old)
    assert failures == {"raw_refund_dates_match_status": "payments has no column refund_date"}


@pytest.mark.parametrize(
    "end, ended", [("2024-02-25 23:59:59", True), ("2024-02-26 00:00", False), ("2024-02-26 00:00:01", False)]
)
def test_a_session_has_ended_only_before_the_cutoff(data, end, ended):
    """If it has, the week needs a value and the nulls of the fixture are wrong."""
    running = data.sessions["user_id"] == STILL_RUNNING
    last = data.sessions.index[running].max()
    data.sessions.loc[last, "end_time"] = pd.Timestamp(end)
    assert set(run_checks(data)) == ({"weekly_streaming_nulls_match_inactive_weeks"} if ended else set())


@pytest.mark.parametrize("start, predicted", [("2024-02-12 00:00", True), ("2024-02-11 22:00", False)])
def test_predicted_users_are_counted_from_the_raw_sessions(data, start, predicted):
    """STOPPED gets one more session. If it makes them a predicted user, they are missing."""
    session = {"user_id": STOPPED, "start_time": pd.Timestamp(start)}
    session["end_time"] = session["start_time"] + pd.Timedelta(minutes=30)
    sessions = pd.concat([data.sessions, pd.DataFrame([session])], ignore_index=True)
    failures = set(run_checks(dataclasses.replace(data, sessions=sessions)))
    assert ("splits_disjoint_and_exhaustive" in failures) == predicted
    assert ("splits_have_all_rows" in failures) == predicted


def test_a_user_who_is_not_predicted_must_not_be_in_a_split(data):
    """Same number of rows, so only the comparison of the users finds it."""
    ids = data.lstm["train"]["user_ids"]
    data.xgb["train"].rename(index={ids[0]: STOPPED}, inplace=True)
    data.lstm["train"]["user_ids"] = np.where(ids == ids[0], STOPPED, ids)
    failures = run_checks(data)
    assert "splits_have_all_rows" not in failures
    assert "1 users without a session" in failures["splits_disjoint_and_exhaustive"]


def test_only_the_raw_sessions_reveal_two_swapped_labels(data):
    _swap_two_labels_in_both_formats(data)
    assert set(run_checks(data)) == {"labels_match_raw_sessions"}


def test_an_answer_column_in_every_file_is_reported(data):
    for s in SPLITS:
        lstm = data.lstm[s]
        lstm["X"] = np.concatenate([lstm["X"], np.tile(lstm["y"][:, None, None], (1, 4, 1))], axis=2)
        lstm["feature_names"] = np.append(lstm["feature_names"], "churn")
    data.weekly["churn"] = 0
    assert "churn" in run_checks(data)["splits_same_schema"]


def test_the_window_option_moves_the_labels(folders, capsys):
    """The fixture has no sessions in weeks 11-12, so everybody would count as churned there."""
    assert main([*folders, "--obs-start-week", "7"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  raw_sessions_cover_prediction_window: no sessions on 14 days" in out
    assert "FAIL  labels_match_raw_sessions" in out


@pytest.mark.parametrize(
    "n_users, extra_churners, passes",
    [
        (7_500, 37, True), (7_500, 38, False),  # 0.5 pp, as for the 50K and 200K datasets
        (600, 2, True), (600, 4, False),
        (300, 2, True), (300, 4, False),  # `--scale tiny`: a user is 0.33 pp, rounding is not an error
    ],
)
def test_allowed_churn_rate_difference(data, n_users, extra_churners, passes):
    def split(churners):
        return pd.DataFrame({"churn": np.arange(n_users) < churners}, dtype=int)

    xgb = {"train": split(30), "val": split(30), "test": split(30 + extra_churners)}
    result = run_checks(dataclasses.replace(data, xgb=xgb))
    assert ("labels_stratified" not in result) == passes


def test_missing_column_is_a_failure_not_a_crash(data):
    failures = run_checks(dataclasses.replace(data, weekly=data.weekly.drop(columns="avg_fps")))
    assert "KeyError" in failures["weekly_streaming_nulls_match_inactive_weeks"]


@pytest.fixture
def folders(data, tmp_path):
    """Write `data` to disk the way the pipelines do; return the CLI arguments."""
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    processed.mkdir()
    data.users.to_parquet(raw / "users.parquet")
    data.sessions.to_parquet(raw / "session_logs.parquet")
    data.events.to_parquet(raw / "subscription_events.parquet")
    data.payments.to_parquet(raw / "payments.parquet")
    data.weekly.to_parquet(processed / "weekly_features.parquet")
    for s in SPLITS:
        data.xgb[s].to_parquet(processed / f"xgboost_{s}.parquet")
        np.savez(processed / f"lstm_{s}.npz", **data.lstm[s])
    return ["--raw-dir", str(raw), "--processed-dir", str(processed)]


def test_cli_exit_codes(data, folders, tmp_path, capsys):
    assert main(folders) == 0
    assert "FAIL" not in capsys.readouterr().out

    data.xgb["val"].assign(persona="regular").to_parquet(
        tmp_path / "processed" / "xgboost_val.parquet"
    )
    assert main(folders) == 1
    assert "FAIL  splits_same_schema" in capsys.readouterr().out

    (tmp_path / "raw" / "users.parquet").unlink()
    assert main(folders) == 2


@pytest.mark.parametrize("data_dir, error", [("typo", True), ("", False), (None, False)])
def test_a_missing_build_is_an_error_only_if_it_was_named(tmp_path, data_dir, error):
    """tests/test_data_invariants.py in a copy of the repo without data/."""
    shutil.copytree(REPO_ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "tests").mkdir()
    for name in ("pyproject.toml", "tests/__init__.py", "tests/test_data_invariants.py"):
        shutil.copy(REPO_ROOT / name, tmp_path / name)
    env = {k: v for k, v in os.environ.items() if k != "GFN_DATA_DIR"}
    if data_dir is not None:
        env["GFN_DATA_DIR"] = data_dir
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-m", "data", "tests/"],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert (done.returncode != 0) == error, done.stdout
    if error:
        assert f"GFN_DATA_DIR=typo: no dataset in {tmp_path / 'typo' / 'processed'}" in done.stdout
    else:
        assert " skipped" in done.stdout and "passed" not in done.stdout
