"""The Spark features with window parameters, on the 72 users of tests/golden.

Skipped where pyspark is not installed, like tests/test_feature_engineering.py.
"""

import datetime
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from src.feature_engineering.pipeline import build_weekly_features  # noqa: E402
from src.windows import DEFAULT_WINDOWS, Windows  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"
TABLES = ("users", "session_logs", "game_catalog", "subscription_events", "payments")
DATE_COLS = {
    "users": ["signup_date"], "session_logs": ["start_time", "end_time"],
    "subscription_events": ["event_date"], "payments": ["payment_date", "refund_date"],
}


@pytest.fixture(scope="module")
def build():
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.codegen.wholeStage", "false")
        .config("spark.sql.codegen.factoryMode", "NO_CODEGEN")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
    )

    def run(windows: Windows, moved_by: datetime.timedelta = datetime.timedelta(0)) -> pd.DataFrame:
        tables = {t: spark.read.parquet(str(GOLDEN / "raw" / f"{t}.parquet")) for t in TABLES}
        for table, cols in DATE_COLS.items():
            for col in cols:
                kind = tables[table].schema[col].dataType
                tables[table] = tables[table].withColumn(
                    col, (F.col(col) + F.lit(moved_by)).cast(kind)
                )
        rows = build_weekly_features(spark, *(tables[t] for t in TABLES), windows).collect()
        frame = pd.DataFrame([r.asDict() for r in rows])
        return frame.sort_values(["user_id", "week_num"]).reset_index(drop=True)

    yield run
    spark.stop()


def _assert_same(actual, expected):
    assert list(actual.columns) == list(expected.columns)
    # Sums of floats may differ in the last bits with the order of the rows.
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12, check_dtype=False)


def test_default_features_are_unchanged(build):
    _assert_same(build(DEFAULT_WINDOWS), pd.read_parquet(GOLDEN / "weekly_features.parquet"))


def test_no_date_is_left_hard_coded(build):
    """Everything moved by two weeks, seen through windows moved by two weeks, looks the same."""
    moved = build(Windows(obs_start_week=7), moved_by=datetime.timedelta(weeks=2))
    _assert_same(moved, pd.read_parquet(GOLDEN / "weekly_features.parquet"))


def test_a_two_week_window(build):
    """What drift monitoring uses. Each week's own numbers do not depend on the window around it."""
    short = build(Windows(obs_start_week=7, obs_weeks=2))
    assert sorted(short["week_num"].unique()) == [1, 2]
    long = pd.read_parquet(GOLDEN / "weekly_features.parquet").query("week_num >= 3")
    for col in ("weekly_session_count", "total_playtime_min", "avg_latency", "daily_playtime_std"):
        pd.testing.assert_series_equal(
            short[col], long[col].reset_index(drop=True), rtol=1e-12, check_dtype=False
        )
    assert short["longest_inactive_days"].max() == 14
