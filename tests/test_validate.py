"""Checks in src.dataset.validate, on a small synthetic dataset.

The point is to prove the checks can fail: each case breaks one thing and expects
the matching check to report it.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.dataset.aggregation import (
    LAST_COLS,
    MEAN_COLS,
    STATIC_COLS,
    aggregate_xgboost,
    reshape_lstm,
)
from src.dataset.validate import CHECKS, SPLITS, Datasets, main, run_checks

# Sessions per week for weeks 1-4, and users of that persona in each split.
PERSONAS = {
    "hardcore": ([14, 14, 14, 14], 2),
    "regular": ([6, 6, 6, 6], 4),
    "casual": ([2, 2, 2, 2], 2),
    "about_to_churn": ([5, 4, 3, 1], 2),
}
QUALITY_AND_GAME_COLS = [
    "avg_latency", "avg_fps", "frame_drop_rate", "disconnect_rate", "avg_bitrate",
    "avg_jitter", "packet_loss_avg", "crash_exit_ratio", "unique_games_played",
    "top_game_concentration", "genre_entropy",
]


def _user_weeks(user_id: str, persona: str) -> list[dict]:
    sessions = list(PERSONAS[persona][0])
    if user_id == "train_casual_0":
        sessions[1] = 0  # one zero-session week, so the null checks have a real case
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
            row |= dict.fromkeys(QUALITY_AND_GAME_COLS, np.nan)
        rows.append(row)
    return rows


@pytest.fixture
def data() -> Datasets:
    users = pd.DataFrame(
        [
            {"user_id": f"{split}_{persona}_{i}", "persona": persona}
            for split in SPLITS
            for persona, (_, n_users) in PERSONAS.items()
            for i in range(n_users)
        ]
    )
    weekly = pd.DataFrame(
        [row for u in users.itertuples() for row in _user_weeks(u.user_id, u.persona)]
    )
    labels = users[["user_id"]].assign(churn=(users["persona"] == "about_to_churn").astype(int))
    xgb = aggregate_xgboost(weekly, labels)
    X, y, ids, names = reshape_lstm(weekly, labels)
    # Everybody except the churners plays on each day of the prediction window, 2024-02-26 to 03-10.
    sessions = pd.MultiIndex.from_product(
        [users.loc[labels["churn"] == 0, "user_id"], pd.date_range("2024-02-26 20:00", periods=14)],
        names=["user_id", "start_time"],
    ).to_frame(index=False)
    in_split = {s: np.array([u.startswith(s) for u in ids]) for s in SPLITS}
    return Datasets(
        users=users,
        weekly=weekly,
        xgb={s: xgb[xgb.index.str.startswith(s)].copy() for s in SPLITS},
        lstm={
            s: {"X": X[m], "y": y[m], "user_ids": ids[m], "feature_names": np.array(names)}
            for s, m in in_split.items()
        },
        sessions=sessions,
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


BREAKAGES = {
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
