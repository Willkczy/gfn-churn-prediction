"""Shared base DataFrames used by multiple feature sections.

`obs_sessions` is the obs-window-filtered sessions table with `week_num`
(window-local 1..4) and `duration_min` derived columns, and with `end_time` capped
at the prediction cutoff. `user_date_scaffold` is the user × calendar-day cross
product used by anything that needs to count 0-session days (longest inactive
streak, daily playtime volatility). It covers every user in the users table: one
without any session in the window is inactive on all 28 days, not unknown.
"""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .config import OBS_END, OBS_START


def build_obs_sessions(sessions: DataFrame) -> DataFrame:
    # A session still running at OBS_END has no end time yet when the prediction is made.
    # Keep it, but count only the time up to the cutoff (temporal_conventions.md §2).
    cutoff = F.lit(OBS_END).cast(sessions.schema["end_time"].dataType)
    return (
        sessions.filter(
            (F.col("start_time").cast("date") >= F.lit(OBS_START))
            & (F.col("start_time").cast("date") < F.lit(OBS_END))
        )
        .withColumn(
            "end_time",
            F.when(F.col("end_time") > cutoff, cutoff).otherwise(F.col("end_time")),
        )
        .withColumn(
            "week_num",
            (F.datediff(F.col("start_time").cast("date"), F.lit(OBS_START)) / 7).cast("int") + 1,
        )
        .withColumn(
            "duration_min",
            (F.unix_timestamp("end_time") - F.unix_timestamp("start_time")) / 60.0,
        )
    )


def build_user_date_scaffold(spark: SparkSession, users: DataFrame) -> DataFrame:
    obs_dates = spark.sql(
        f"""
        SELECT explode(sequence(
            to_date('{OBS_START}'),
            date_sub(to_date('{OBS_END}'), 1),
            interval 1 day
        )) AS date
        """
    ).withColumn(
        "week_num",
        (F.datediff(F.col("date"), F.lit(OBS_START)) / 7).cast("int") + 1,
    )
    return users.select("user_id").crossJoin(obs_dates)
