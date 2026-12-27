"""XGBoost flat aggregation + LSTM 3D tensor reshape.

XGBoost: one row per user. Aggregation by feature type — see
`configs/feature_spec.md` for the column-by-column rationale.

LSTM: (users, weeks, num_features) tensor, 4 weeks by default. NaN-fill strategy is
also documented in `configs/feature_spec.md`.
"""

import numpy as np
import pandas as pd

from src.windows import DEFAULT_WINDOWS

# --- Feature column classification ---
# These lists mirror Section 2 of phase3_dataset_construction.ipynb.

MEAN_COLS = [
    "weekly_session_count", "avg_session_duration_min", "total_playtime_min",
    "peak_hour_ratio", "weekend_ratio", "session_regularity",
    "weekly_session_count_norm", "total_playtime_min_norm",
    "avg_latency", "avg_fps", "frame_drop_rate", "disconnect_rate",
    "avg_bitrate", "avg_jitter", "packet_loss_avg", "crash_exit_ratio",
    "unique_games_played", "top_game_concentration", "genre_entropy",
    "daily_playtime_std", "daily_playtime_cv", "session_duration_std",
]

LAST_COLS = [
    "session_count_wow_change", "playtime_wow_change",
    "session_count_vs_baseline", "playtime_vs_baseline",
    "longest_inactive_days", "new_game_trial_rate",
]

EXTRA_LAST_COLS = [
    "weekly_session_count", "total_playtime_min", "crash_exit_ratio",
]

STATIC_COLS = [
    "current_tier_numeric", "days_since_signup",
    "tier_changes_count", "has_downgraded",
    "total_spend_last_4w", "payment_count_last_4w",
    "failed_payment_count", "refund_count",
    "days_since_last_payment", "payment_frequency_change",
]

XGB_FEATURE_COLS = [
    *MEAN_COLS,
    *(f"{c}_last" for c in LAST_COLS + EXTRA_LAST_COLS),
    *STATIC_COLS,
    "playtime_slope",
]

# Every column the LSTM may see, in the order of weekly_features.parquet. The saved LSTM models and
# scalers depend on this order.
LSTM_FEATURE_COLS = [
    "weekly_session_count", "avg_session_duration_min", "total_playtime_min",
    "peak_hour_ratio", "weekend_ratio", "session_regularity",
    "weekly_session_count_norm", "total_playtime_min_norm",
    "session_count_wow_change", "playtime_wow_change",
    "session_count_vs_baseline", "playtime_vs_baseline", "longest_inactive_days",
    "avg_latency", "avg_fps", "frame_drop_rate", "disconnect_rate",
    "avg_bitrate", "avg_jitter", "packet_loss_avg", "crash_exit_ratio",
    "unique_games_played", "top_game_concentration", "genre_entropy", "new_game_trial_rate",
    "daily_playtime_std", "daily_playtime_cv", "session_duration_std",
    *STATIC_COLS,
]


def _compute_slope(group: pd.DataFrame) -> float:
    """Linear slope of total_playtime_min across the obs weeks."""
    x = group["week_num"].values.astype(float)
    y = group["total_playtime_min"].values.astype(float)
    n = len(x)
    return (n * np.dot(x, y) - x.sum() * y.sum()) / (
        n * np.dot(x, x) - x.sum() ** 2
    )


def _require_full_weeks(weekly_features: pd.DataFrame, obs_weeks: int) -> None:
    """Every user has each week from 1 to `obs_weeks` exactly once.

    The number of rows alone is not enough: with 3 weeks of one user and 5 of the next, the reshape
    for the LSTM would give the first user a week of the second.
    """
    n_users = weekly_features["user_id"].nunique()
    if len(weekly_features) != n_users * obs_weeks:
        raise ValueError(
            f"Expected {n_users * obs_weeks} rows ({obs_weeks} weeks x {n_users} users), "
            f"got {len(weekly_features)}"
        )
    keys = weekly_features[["user_id", "week_num"]]
    wrong = keys.duplicated() | ~keys["week_num"].isin(range(1, obs_weeks + 1))
    if wrong.any():
        raise ValueError(
            f"{int(wrong.sum())} rows repeat a week or are outside weeks 1-{obs_weeks}, "
            f"first: {keys[wrong].iloc[0].to_dict()}"
        )


def aggregate_features(
    weekly_features: pd.DataFrame, obs_weeks: int = DEFAULT_WINDOWS.obs_weeks
) -> pd.DataFrame:
    """One row per user with the XGBoost features, without the label."""
    wf = weekly_features
    _require_full_weeks(wf, obs_weeks)

    agg_mean = wf.groupby("user_id")[MEAN_COLS].mean()

    last_week = wf[wf["week_num"] == obs_weeks].set_index("user_id")
    agg_last = last_week[LAST_COLS].rename(columns={c: f"{c}_last" for c in LAST_COLS})
    agg_extra_last = last_week[EXTRA_LAST_COLS].rename(
        columns={c: f"{c}_last" for c in EXTRA_LAST_COLS}
    )

    agg_static = wf.drop_duplicates("user_id").set_index("user_id")[STATIC_COLS]

    agg_slope = wf.groupby("user_id").apply(_compute_slope, include_groups=False)
    agg_slope.name = "playtime_slope"

    return (
        agg_mean.join(agg_last)
        .join(agg_extra_last)
        .join(agg_static)
        .join(agg_slope)
    )


def aggregate_xgboost(
    weekly_features: pd.DataFrame,
    labels: pd.DataFrame,
    obs_weeks: int = DEFAULT_WINDOWS.obs_weeks,
) -> pd.DataFrame:
    return aggregate_features(weekly_features, obs_weeks).join(labels.set_index("user_id"))


# LSTM NaN fill strategy (see configs/feature_spec.md)
_LSTM_FILL_ZERO = [
    "session_count_wow_change", "playtime_wow_change", "new_game_trial_rate",
]
_LSTM_FILL_ONE = [
    "session_count_vs_baseline", "playtime_vs_baseline",
]
_LSTM_FILL_NEG_ONE = ["days_since_last_payment"]
_LSTM_FILL_ZERO_TAIL = ["payment_frequency_change"]


def reshape_lstm(
    weekly_features: pd.DataFrame,
    labels: pd.DataFrame,
    obs_weeks: int = DEFAULT_WINDOWS.obs_weeks,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return (X, y, user_ids, feature_names)."""
    lstm_feature_cols = list(LSTM_FEATURE_COLS)
    # Refuse instead of ignore: an unknown column could be the label or something close to it.
    difference = set(weekly_features.columns) ^ {"user_id", "week_num", *lstm_feature_cols}
    if difference:
        raise ValueError(f"Missing or unknown weekly feature columns: {sorted(difference)}")

    lstm_df = weekly_features.copy()
    lstm_df[_LSTM_FILL_ZERO] = lstm_df[_LSTM_FILL_ZERO].fillna(0.0)
    lstm_df[_LSTM_FILL_ONE] = lstm_df[_LSTM_FILL_ONE].fillna(1.0)
    lstm_df[_LSTM_FILL_NEG_ONE] = lstm_df[_LSTM_FILL_NEG_ONE].fillna(-1)
    lstm_df[_LSTM_FILL_ZERO_TAIL] = lstm_df[_LSTM_FILL_ZERO_TAIL].fillna(0.0)
    # Any remaining NaN (session_duration_std, daily_playtime_cv from low-session weeks) -> 0
    lstm_df[lstm_feature_cols] = lstm_df[lstm_feature_cols].fillna(0.0)

    lstm_df = lstm_df.sort_values(["user_id", "week_num"])
    user_ids = lstm_df["user_id"].unique()
    n_users = len(user_ids)
    n_features = len(lstm_feature_cols)

    _require_full_weeks(lstm_df, obs_weeks)
    X = lstm_df[lstm_feature_cols].values.reshape(n_users, obs_weeks, n_features)
    y = labels.set_index("user_id").loc[user_ids, "churn"].values

    return X, y, user_ids, lstm_feature_cols
