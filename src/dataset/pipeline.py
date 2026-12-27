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
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import PROCESSED_DIR, RAW_DIR

from .aggregation import aggregate_xgboost, reshape_lstm
from .labels import compute_churn_labels
from .split import stratified_split


def run(
    raw_dir: str | Path = RAW_DIR,
    processed_dir: str | Path = PROCESSED_DIR,
) -> None:
    weekly_features = pd.read_parquet(f"{processed_dir}/weekly_features.parquet")
    users = pd.read_parquet(f"{raw_dir}/users.parquet", columns=["user_id"])
    sessions = pd.read_parquet(
        f"{raw_dir}/session_logs.parquet", columns=["user_id", "start_time"]
    )

    labels = compute_churn_labels(users, sessions)
    print(
        f"Churn rate: {labels['churn'].mean():.1%} "
        f"({int(labels['churn'].sum()):,} / {len(labels):,})"
    )

    xgb_df = aggregate_xgboost(weekly_features, labels)
    X_lstm, y_lstm, user_ids, feature_names = reshape_lstm(weekly_features, labels)
    print(f"XGBoost: {xgb_df.shape}   LSTM X: {X_lstm.shape}")

    splits = stratified_split(labels, user_ids)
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
    args = parser.parse_args(argv)
    run(raw_dir=args.raw_dir, processed_dir=args.processed_dir)


if __name__ == "__main__":
    main()
