"""Churn label generation.

`churn = 1` iff a user has zero sessions in the prediction window
(calendar weeks 9-10 by default, see `src/windows.py`). Returned DataFrame is keyed by `user_id` and has
a single `churn` column of {0, 1}.
"""

import pandas as pd

from src.windows import DEFAULT_WINDOWS, Windows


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
