"""End-to-end Phase 3 pipeline.

Reads:
  - <processed-dir>/weekly_features.parquet (Phase 2 output)
  - <raw-dir>/users.parquet
  - <raw-dir>/session_logs.parquet

Writes:
  - <processed-dir>/xgboost_{train,val,test}.parquet
  - <processed-dir>/lstm_{train,val,test}.npz

Run (the directories default to the repo's data/raw and data/processed):
  uv run python -m src.dataset.pipeline [--raw-dir DIR] [--processed-dir DIR]
      [--obs-start-week N ...] [--split-from DIR]

Only users with a session in the last two weeks before the cutoff are in the splits (since v3,
configs/data_design.md). weekly_features.parquet keeps everybody.

The window options must be the ones weekly_features.parquet was built with. `--split-from` keeps
every user in the split they have in another dataset, so that models trained on either dataset
can be compared on users neither has seen (docs/phase7_retraining.md). It stops if that dataset has
other users than the predicted ones, as datasets of another window or from before v3 do.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import PROCESSED_DIR, RAW_DIR
from src.windows import DEFAULT_WINDOWS, Windows, add_window_arguments, windows_from

from .aggregation import aggregate_xgboost, reshape_lstm
from .config import ACTIVE_DAYS
from .labels import compute_churn_labels, predicted_users, prediction_days_without_sessions
from .split import stratified_split


def _require_same_window(
    weekly_features: pd.DataFrame, sessions: pd.DataFrame, windows: Windows
) -> None:
    """Features of one window with labels of another would look fine and be wrong."""
    day = sessions["start_time"].dt.date
    in_window = int(((day >= windows.obs_start) & (day < windows.obs_end)).sum())
    counted = int(weekly_features["weekly_session_count"].sum())
    if counted != in_window:
        raise ValueError(
            f"weekly_features has {counted:,} sessions, the raw data has {in_window:,} in the "
            f"observation window. Was it built with other windows than this? ({windows})"
        )


def _require_complete_prediction_window(sessions: pd.DataFrame, windows: Windows) -> None:
    missing = prediction_days_without_sessions(sessions, windows)
    if missing:
        raise ValueError(
            f"The raw data has no sessions on {len(missing)} days of the prediction window, "
            f"first {missing[0]}. Is it complete? ({windows})"
        )


def load_split_ids(processed_dir: str | Path) -> dict[str, np.ndarray]:
    """The user ids of each split of an existing dataset, in their saved order."""
    ids = {}
    for name in ("train", "val", "test"):
        with np.load(f"{processed_dir}/lstm_{name}.npz", allow_pickle=True) as npz:
            ids[name] = npz["user_ids"]
    return ids


def run(
    raw_dir: str | Path = RAW_DIR,
    processed_dir: str | Path = PROCESSED_DIR,
    windows: Windows = DEFAULT_WINDOWS,
    split_from: str | Path | None = None,
) -> None:
    print(f"Windows: {windows}")
    weekly_features = pd.read_parquet(f"{processed_dir}/weekly_features.parquet")
    users = pd.read_parquet(f"{raw_dir}/users.parquet", columns=["user_id"])
    sessions = pd.read_parquet(
        f"{raw_dir}/session_logs.parquet", columns=["user_id", "start_time"]
    )

    _require_same_window(weekly_features, sessions, windows)
    _require_complete_prediction_window(sessions, windows)
    labels = compute_churn_labels(users, sessions, windows)
    print(
        f"Churn rate: {labels['churn'].mean():.1%} "
        f"({int(labels['churn'].sum()):,} / {len(labels):,})"
    )

    is_predicted = labels["user_id"].isin(predicted_users(sessions, windows))
    dropped = labels[~is_predicted]
    print(
        f"Not predicted, no session in the last {ACTIVE_DAYS} days before {windows.obs_end}: "
        f"{len(dropped):,} users, {int(dropped['churn'].sum()):,} of them churners"
    )
    labels = labels[is_predicted].reset_index(drop=True)
    if labels.empty:
        raise ValueError(f"No user has a session in the last {ACTIVE_DAYS} days ({windows})")
    weekly_features = weekly_features[weekly_features["user_id"].isin(labels["user_id"])]

    xgb_df = aggregate_xgboost(weekly_features, labels, windows.obs_weeks)
    X_lstm, y_lstm, user_ids, feature_names = reshape_lstm(
        weekly_features, labels, windows.obs_weeks
    )
    print(f"XGBoost: {xgb_df.shape}   LSTM X: {X_lstm.shape}")

    if split_from is None:
        splits = stratified_split(labels, user_ids)
    else:
        splits = load_split_ids(split_from)
        if set(np.concatenate(list(splits.values()))) != set(user_ids):
            raise ValueError(
                f"{split_from} does not hold the same users as the {len(user_ids):,} predicted here"
            )
    for name, ids in splits.items():
        cn = int(labels.set_index("user_id").loc[ids, "churn"].sum())
        print(f"  {name:<5} {len(ids):>6,} users  churn={cn:>5,} ({cn/len(ids):.1%})")

    os.makedirs(processed_dir, exist_ok=True)
    uid_to_row = {uid: i for i, uid in enumerate(user_ids)}

    for split_name, split_ids in splits.items():
        split_id_set = set(split_ids)
        xgb_split = xgb_df.loc[xgb_df.index.isin(split_id_set)]
        xgb_split.to_parquet(f"{processed_dir}/xgboost_{split_name}.parquet")

        row_idx = np.array([uid_to_row[uid] for uid in split_ids])
        np.savez(
            f"{processed_dir}/lstm_{split_name}.npz",
            X=X_lstm[row_idx],
            y=y_lstm[row_idx],
            user_ids=np.array(split_ids),
            feature_names=np.array(feature_names),
        )

    print(f"Saved 6 split files to {processed_dir}/")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the train/val/test datasets.")
    parser.add_argument(
        "--raw-dir", type=Path, default=RAW_DIR, help="default: %(default)s"
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="holds weekly_features.parquet; splits are written here (default: %(default)s)",
    )
    parser.add_argument(
        "--split-from", type=Path, help="dataset folder to take the train/val/test users from"
    )
    add_window_arguments(parser)
    args = parser.parse_args(argv)
    run(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        windows=windows_from(args),
        split_from=args.split_from,
    )


if __name__ == "__main__":
    main()
