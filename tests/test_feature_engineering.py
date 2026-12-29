"""Spark feature engineering on a handful of hand-built sessions.

Skipped where pyspark is not installed: the uv environment and CI. Run it with a Python that has
pyspark and pytest, e.g. in the Spark dev container:
    python -m pytest tests/test_feature_engineering.py

Starting Spark is slow, so every case is a user in one dataset and the pipeline runs once.
"""

from datetime import date, datetime

import pytest

pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402

from src.feature_engineering.pipeline import build_weekly_features  # noqa: E402

# Same types as the parquet files in data/raw: timestamps without a time zone.
SESSION_SCHEMA = """
    session_id string, user_id string, game_id string,
    start_time timestamp_ntz, end_time timestamp_ntz,
    avg_latency_ms double, avg_fps double, total_frame_drops long, disconnect_count long,
    avg_bitrate_mbps double, avg_jitter_ms double, packet_loss_rate double, exit_type string
"""
CUTOFF = datetime(2024, 2, 26)  # prediction time: end of calendar week 8

BASELINE = (datetime(2024, 1, 10, 20), datetime(2024, 1, 10, 22))  # 120 min = 30 per week
WEEK_7 = (datetime(2024, 2, 14, 20), datetime(2024, 2, 14, 21))
WEEK_8 = (datetime(2024, 2, 20, 20), datetime(2024, 2, 20, 22))


def _overlapping_at_cutoff(first_end, second_end):
    """Two sessions that overlap: the gap between them uses the first one's end time."""
    return [
        (datetime(2024, 2, 25, 22), first_end),
        (datetime(2024, 2, 25, 23), second_end),
    ]


SESSIONS = {
    "crosses_cutoff": [
        BASELINE, WEEK_7, WEEK_8, (datetime(2024, 2, 25, 23), datetime(2024, 2, 26, 1, 30)),
    ],
    "ends_at_cutoff": [BASELINE, WEEK_7, WEEK_8, *_overlapping_at_cutoff(CUTOFF, CUTOFF)],
    "ends_much_later": [
        BASELINE, WEEK_7, WEEK_8,
        *_overlapping_at_cutoff(datetime(2024, 2, 26, 11), datetime(2024, 2, 26, 9)),
    ],
    "only_ends_at_cutoff": [WEEK_7, (datetime(2024, 2, 25, 22), CUTOFF)],
    "only_ends_just_before": [WEEK_7, (datetime(2024, 2, 25, 22), datetime(2024, 2, 25, 23, 59, 59))],
    "crosses_other_weeks": [
        (datetime(2024, 1, 28, 23), datetime(2024, 1, 29, 1)),  # baseline -> observation
        (datetime(2024, 2, 11, 23), datetime(2024, 2, 12, 2)),  # calendar week 6 -> 7
    ],
    "stopped_before_week_5": [BASELINE],
    "never_played": [],
}


@pytest.fixture(scope="module")
def weekly():
    """Return {user_id: [feature rows of week_num 1, 2, 3, 4]}."""
    spark = (
        SparkSession.builder.master("local[1]")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        # Compiling the query plan takes longer than running it on a few rows.
        .config("spark.sql.codegen.wholeStage", "false")
        .config("spark.sql.codegen.factoryMode", "NO_CODEGEN")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
    )
    session_rows = [
        (f"{user}-{i}", user, "G1", start, end, 30.0, 60.0, 100, 0, 25.0, 10.0, 0.01, "normal")
        for user, sessions in SESSIONS.items()
        for i, (start, end) in enumerate(sessions)
    ]
    features = build_weekly_features(
        spark,
        users=spark.createDataFrame(
            [(u, date(2023, 6, 1), "free") for u in SESSIONS],
            "user_id string, signup_date date, subscription_tier string",
        ),
        sessions=spark.createDataFrame(session_rows, SESSION_SCHEMA),
        games=spark.createDataFrame([("G1", "RPG")], "game_id string, genre string"),
        sub_events=spark.createDataFrame(
            [], "event_id string, user_id string, event_date date, event_type string"
        ),
        payments=spark.createDataFrame(
            [],
            "payment_id string, user_id string, payment_date date, amount_usd double, "
            "status string, refund_date date",
        ),
    )
    rows = [r.asDict() for r in features.orderBy("user_id", "week_num").collect()]
    spark.stop()
    return {u: [r for r in rows if r["user_id"] == u] for u in SESSIONS}


# --- Prediction cutoff ---------------------------------------------------------------------

def test_playtime_stops_at_the_prediction_cutoff(weekly):
    week_4 = weekly["crosses_cutoff"][3]
    assert week_4["weekly_session_count"] == 2
    assert week_4["total_playtime_min"] == pytest.approx(120 + 60)  # not 120 + 150
    assert week_4["avg_session_duration_min"] == pytest.approx(90)
    assert week_4["playtime_vs_baseline"] == pytest.approx(180 / 30)


def test_no_feature_depends_on_how_long_a_session_runs_past_the_cutoff(weekly):
    for at_cutoff, later in zip(weekly["ends_at_cutoff"], weekly["ends_much_later"], strict=True):
        assert later | {"user_id": None} == at_cutoff | {"user_id": None}


def test_a_session_ending_at_the_cutoff_has_no_quality_but_all_its_minutes(weekly):
    """A session that starts at the cutoff may have ended it, so how it ended is not known yet."""
    quality = [
        "avg_latency", "avg_fps", "frame_drop_rate", "disconnect_rate",
        "avg_bitrate", "avg_jitter", "packet_loss_avg", "crash_exit_ratio",
    ]
    week_4 = weekly["only_ends_at_cutoff"][3]
    assert [week_4[c] for c in quality] == [None] * 8
    assert (week_4["weekly_session_count"], week_4["total_playtime_min"]) == (1, 120)
    assert weekly["only_ends_just_before"][3]["avg_latency"] == 30.0


def test_sessions_across_other_week_boundaries_keep_their_full_length(weekly):
    """A session belongs to the week it starts in; only the cutoff hides anything."""
    rows = weekly["crosses_other_weeks"]
    assert [r["total_playtime_min"] for r in rows] == [0, 180, 0, 0]
    assert rows[1]["playtime_vs_baseline"] == pytest.approx(180 / 30)


# --- Users without any session in the observation window -----------------------------------

@pytest.mark.parametrize("user", ["stopped_before_week_5", "never_played"])
def test_user_without_sessions_is_inactive_every_day(weekly, user):
    # The streak keeps running from week to week: 28 days at the end of the window, not 0.
    assert [r["longest_inactive_days"] for r in weekly[user]] == [7, 14, 21, 28]
    assert [r["weekly_session_count"] for r in weekly[user]] == [0, 0, 0, 0]


def test_user_who_stopped_playing_is_at_zero_percent_of_baseline(weekly):
    # A null here becomes 1.0 ("same as usual") in the LSTM input.
    for col in ("session_count_vs_baseline", "playtime_vs_baseline"):
        assert [r[col] for r in weekly["stopped_before_week_5"]] == [0, 0, 0, 0]
        # Without baseline sessions there is nothing to compare with.
        assert [r[col] for r in weekly["never_played"]] == [None] * 4


def test_inactive_streak_of_an_active_user(weekly):
    # Sessions on 02-14, 02-20 and 02-25; the window starts on 01-29.
    streaks = [r["longest_inactive_days"] for r in weekly["crosses_cutoff"]]
    assert streaks == [7, 14, 16, 5]
