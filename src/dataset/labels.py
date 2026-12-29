"""Churn label generation, and who is predicted.

`churn = 1` iff a user has zero sessions in the prediction window
(calendar weeks 9-10 by default, see `src/windows.py`). Returned DataFrame is keyed by `user_id` and has
a single `churn` column of {0, 1}.

Labels exist for every user. Only users who still play are predicted, see `predicted_users`.
"""

import datetime

import pandas as pd

from src.windows import DEFAULT_WINDOWS, Windows

from .config import ACTIVE_DAYS


def prediction_days_without_sessions(
    sessions: pd.DataFrame, windows: Windows = DEFAULT_WINDOWS
) -> list[datetime.date]:
    """Days of the prediction window on which nobody played.

    With thousands of users that means the raw data is incomplete, and everybody who only played
    on the missing days would count as churned. Data missing for a part of a day is not noticed.
    """
    days = pd.date_range(windows.obs_end, windows.pred_end, inclusive="left")
    return [day.date() for day in days.difference(sessions["start_time"].dt.normalize().unique())]


def compute_churn_labels(
    users: pd.DataFrame, sessions: pd.DataFrame, windows: Windows = DEFAULT_WINDOWS
) -> pd.DataFrame:
    if not windows.has_labels:
        # Without this check, everybody would silently count as churned.
        raise ValueError(f"The prediction window runs past the data: {windows}")
    pred_sessions = sessions[
        (sessions["start_time"].dt.date >= windows.obs_end)
        & (sessions["start_time"].dt.date < windows.pred_end)
    ]
    active_in_pred = set(pred_sessions["user_id"].unique())

    labels = users[["user_id"]].copy()
    labels["churn"] = (~labels["user_id"].isin(active_in_pred)).astype(int)
    return labels


def predicted_users(
    sessions: pd.DataFrame, windows: Windows = DEFAULT_WINDOWS
) -> set[str]:
    """Users with a session that starts in the last 14 days of the observation window.

    Whoever has not played for two weeks has already left when the prediction is made.
    """
    cutoff = pd.Timestamp(windows.obs_end)
    start = sessions["start_time"]
    active = (start >= cutoff - pd.Timedelta(days=ACTIVE_DAYS)) & (start < cutoff)
    return set(sessions.loc[active, "user_id"])
