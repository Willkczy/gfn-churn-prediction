"""Shared base DataFrames used by multiple feature sections.

`obs_sessions` is the obs-window-filtered sessions table with `week_num`
(window-local, 1..4 by default), `duration_min` and `ended_before_cutoff` derived columns, and with
`end_time` capped at the prediction cutoff. `user_date_scaffold` is the user × calendar-day cross
product used by anything that needs to count 0-session days (longest inactive
streak, daily playtime volatility). It covers every user in the users table: one
without any session in the window is inactive on every day of it, not unknown.
"""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.windows import DEFAULT_WINDOWS, Windows


def build_obs_sessions(sessions: DataFrame, windows: Windows = DEFAULT_WINDOWS) -> DataFrame:
    # A session still running at the end of the window has no end time yet when the prediction is made.
    # Keep it, but count only the time up to the cutoff (temporal_conventions.md §2). What is only
    # known when a session ends needs `ended_before_cutoff`: the capped end time no longer shows it.
    # Ending exactly at the cutoff is too late: a session that starts at the cutoff may have ended it.
    cutoff = F.lit(windows.obs_end).cast(sessions.schema["end_time"].dataType)
    return (
        sessions.filter(
            (F.col("start_time").cast("date") >= F.lit(windows.obs_start))
            & (F.col("start_time").cast("date") < F.lit(windows.obs_end))
        )
        .withColumn("ended_before_cutoff", F.col("end_time") < cutoff)
        .withColumn(
            "end_time",
            F.when(F.col("end_time") > cutoff, cutoff).otherwise(F.col("end_time")),
        )
        .withColumn(
            "week_num",
            (F.datediff(F.col("start_time").cast("date"), F.lit(windows.obs_start)) / 7).cast("int") + 1,
        )
        .withColumn(
            "duration_min",
            (F.unix_timestamp("end_time") - F.unix_timestamp("start_time")) / 60.0,
        )
    )


def build_user_date_scaffold(
    spark: SparkSession, users: DataFrame, windows: Windows = DEFAULT_WINDOWS
) -> DataFrame:
    obs_dates = spark.sql(
        f"""
        SELECT explode(sequence(
            to_date('{windows.obs_start}'),
            date_sub(to_date('{windows.obs_end}'), 1),
            interval 1 day
        )) AS date
        """
    ).withColumn(
        "week_num",
        (F.datediff(F.col("date"), F.lit(windows.obs_start)) / 7).cast("int") + 1,
    )
    return users.select("user_id").crossJoin(obs_dates)
