"""Have the model's input features changed between two windows? (M11, step 2)

Compares the 42 XGBoost features of a reference and a current window with Evidently and writes
an HTML report. Which windows can be compared, and what a detected change means here, is in
docs/phase7_drift.md. In short: use windows of the same length, and expect most changes in this
project to be users who left.

Run (build both windows with the feature pipeline first):
  uv run python -m src.monitoring.drift_report --reference REF.parquet --current CUR.parquet
      [--output FILE.html] [--active-only]
Exit code 0 = nothing drifted, 1 = at least one column drifted.

Evidently's defaults are used and not tuned. Windows need more than 1,000 users, and every column
more than 1,000 values that are not missing in the reference. Then the drift score of a column is
the average distance between the two distributions, in standard deviations of the reference
(Wasserstein distance), or the Jensen-Shannon distance for columns with at most 5 different
values. A score of 0.1 or more counts as drift. Neither score grows with the number of users,
unlike a significance test, which would flag any tiny difference among 50,000 of them.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

# Only Evidently's web UI sends usage data, and this project does not start it. Off anyway.
os.environ.setdefault("DO_NOT_TRACK", "1")

from evidently import DataDefinition, Dataset, Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402

from src.dataset.aggregation import aggregate_features  # noqa: E402
from src.paths import MODELS_DIR  # noqa: E402

MISSING = " is missing"
MIN_USERS = 1_001  # see `compare`


def flat_features(weekly: pd.DataFrame, active_only: bool = False) -> pd.DataFrame:
    """One row per user, the model's input. `active_only` drops users without any session."""
    flat = aggregate_features(weekly, obs_weeks=int(weekly["week_num"].max()))
    return flat[flat["weekly_session_count"] > 0] if active_only else flat


def add_missing_columns(
    reference: pd.DataFrame, current: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add a 0/1 column for each column with missing values.

    Evidently drops missing values before it compares, so it does not see that more of them are
    missing. Columns that are missing for exactly the same users share one 0/1 column.
    """
    reference, current = reference.copy(), current.copy()
    seen = set()
    for col in list(reference.columns):
        ref, cur = reference[col].isna(), current[col].isna()
        pattern = (ref.to_numpy().tobytes(), cur.to_numpy().tobytes())
        if (ref.any() or cur.any()) and pattern not in seen:
            seen.add(pattern)
            reference[col + MISSING], current[col + MISSING] = ref.astype(int), cur.astype(int)
    return reference, current


def compare(
    reference: pd.DataFrame, current: pd.DataFrame, html: Path | None = None
) -> pd.DataFrame:
    """Return one row per column: score, method, drifted, and both means. Highest score first."""
    if list(reference.columns) != list(current.columns):
        raise ValueError("Reference and current have different columns")
    if min(len(reference), len(current)) < MIN_USERS:
        # Below that, Evidently switches to significance tests. Their score is a p-value, where
        # *low* means drift, so the comparison with the threshold below would be backwards.
        raise ValueError(f"At least {MIN_USERS:,} users are needed in each window")
    # Evidently counts per column, without the missing values of the reference.
    few = [c for c in reference.columns if reference[c].notna().sum() < MIN_USERS]
    if few:
        raise ValueError(
            f"Fewer than {MIN_USERS:,} values that are not missing in the reference: {few}"
        )
    reference, current = add_missing_columns(reference, current)
    definition = DataDefinition(numerical_columns=list(reference.columns))
    result = Report([DataDriftPreset()]).run(
        current_data=Dataset.from_pandas(current.reset_index(drop=True), definition),
        reference_data=Dataset.from_pandas(reference.reset_index(drop=True), definition),
    )
    if html is not None:
        html.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(html))

    rows = []
    for metric in result.dict()["metrics"]:
        config = metric["config"]
        if config["type"] == "evidently:metric_v2:ValueDrift":
            col, score = config["column"], float(metric["value"])
            if "p_value" in config["method"]:  # a low score would mean drift, see above
                raise RuntimeError(f"Evidently used a significance test for {col!r}")
            rows.append({
                "column": col, "score": score, "drifted": score >= config["threshold"],
                "method": config["method"],
                "reference_mean": float(reference[col].mean()),
                "current_mean": float(current[col].mean()),
            })
    if {row["column"] for row in rows} != set(reference.columns):  # e.g. after an Evidently update
        raise RuntimeError("Evidently did not report every column")
    table = pd.DataFrame(rows).sort_values("score", ascending=False, ignore_index=True)
    if table["score"].isna().any():
        raise RuntimeError(f"No score for {table.loc[table['score'].isna(), 'column'].tolist()}")
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the features of two windows.")
    parser.add_argument("--reference", type=Path, required=True, help="weekly features, parquet")
    parser.add_argument("--current", type=Path, required=True, help="weekly features, parquet")
    parser.add_argument(
        "--output", type=Path, default=MODELS_DIR / "drift" / "report.html",
        help="HTML report, overwritten (default: %(default)s)",
    )
    parser.add_argument("--active-only", action="store_true", help="only users with a session")
    args = parser.parse_args(argv)

    reference, current = pd.read_parquet(args.reference), pd.read_parquet(args.current)
    weeks = reference["week_num"].nunique(), current["week_num"].nunique()
    if weeks[0] != weeks[1]:
        parser.error(
            f"the windows have {weeks[0]} and {weeks[1]} weeks; counts and sums over windows of "
            "different length differ even if nothing changed. Build both with the same --obs-weeks"
        )
    table = compare(
        flat_features(reference, args.active_only), flat_features(current, args.active_only),
        args.output,
    )
    drifted = table[table["drifted"]]
    print(f"{len(drifted)} of {len(table)} columns drifted. Report: {args.output}")
    print(drifted.drop(columns=["drifted", "method"]).round(3).to_string(index=False))
    return 1 if len(drifted) else 0


if __name__ == "__main__":
    sys.exit(main())
