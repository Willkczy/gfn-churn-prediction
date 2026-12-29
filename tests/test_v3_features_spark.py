"""C3 and C4 of tasks/next-data-version/acceptance.md: the Spark features of v3.

C3 builds the features, changes what nobody can know at the cutoff, builds them again and compares
bit for bit. One test per kind of change, so that a failure says what leaks. It runs on a generated
population (seed 7) and on a sample of the build in `RAW_DIR` of src/paths.py, if there is one. If
`GFN_DATA_DIR` names a build that is not complete, that is an error.

Skipped where pyspark is not installed, like tests/test_feature_engineering.py.
"""

import datetime
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("pyspark")

from pyspark.sql import SparkSession  # noqa: E402

from src.data_generation.generate_game_catalog import generate_game_catalog  # noqa: E402
from src.data_generation.generate_payments import generate_payments  # noqa: E402
from src.data_generation.generate_session_logs import generate_session_logs  # noqa: E402
from src.data_generation.generate_subscription_events import (  # noqa: E402
    generate_subscription_events,
)
from src.feature_engineering.pipeline import build_weekly_features  # noqa: E402
from src.paths import RAW_DIR, REPO_ROOT  # noqa: E402
from src.windows import DEFAULT_WINDOWS, Windows  # noqa: E402
from tests.test_v3_rules import (  # noqa: E402
    CUTOFF,
    INCOMPLETE_BUILDS,
    QUALITY,
    RAW_TABLES,
    SEED,
    collect_with_build,
    make_users,
    missing_build_files,
    quality_differences,
)

missing_build_files()  # stops here if GFN_DATA_DIR names an incomplete build

N_PLAYERS = 600
N_PARALLEL = 4  # feature builds at the same time; each one runs in a single thread
MIN_RUNNING, MIN_LATE_REFUNDS = 100, 20  # from C3
CUTOFF_DAY = CUTOFF.date()
KNOWN_AT_THE_END = (
    "exit_type", "disconnect_count", "total_frame_drops", "input_lag_ms", "packet_loss_rate",
    "avg_latency_ms", "avg_fps", "avg_bitrate_mbps", "avg_jitter_ms",
)


# ---------------------------------------------------------------------------
# Building features
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master(f"local[{N_PARALLEL}]")
        # One partition everywhere and one join strategy: a sum of floats depends on the order of
        # the rows, and the comparison is bit for bit.
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.sql.files.maxPartitionBytes", "1g")
        .config("spark.sql.autoBroadcastJoinThreshold", "-1")
        .config("spark.ui.enabled", "false")
        # The same query runs about 45 times. The compiled code is reused, so compiling pays off here.
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def _write(table: pd.DataFrame, path) -> None:
    """With the column types of data/raw, also where a table is empty or a column all null."""
    kinds = {
        "start_time": pa.timestamp("us"), "end_time": pa.timestamp("us"),
        "event_date": pa.date32(), "payment_date": pa.date32(), "refund_date": pa.date32(),
        "signup_date": pa.date32(), "amount_usd": pa.float64(),
        "disconnect_count": pa.int64(), "total_frame_drops": pa.int64(),
    }
    def kind(column):
        if column in kinds:
            return kinds[column]
        return pa.float64() if column.startswith(("avg_", "input_", "packet_")) else pa.string()

    schema = pa.schema([(c, kind(c)) for c in table.columns])
    pq.write_table(pa.Table.from_pandas(table, schema, preserve_index=False, safe=False), path)


def _features(spark, folder, tables, windows=DEFAULT_WINDOWS) -> list[dict]:
    """Rows of the weekly features, ordered by user and week."""
    folder.mkdir(parents=True)
    frames = []
    for name in RAW_TABLES:
        _write(tables[name], folder / f"{name}.parquet")
        frames.append(spark.read.parquet(str(folder / f"{name}.parquet")))
    rows = [r.asDict() for r in build_weekly_features(spark, *frames, windows).collect()]
    return sorted(rows, key=lambda r: (r["user_id"], r["week_num"]))


# ---------------------------------------------------------------------------
# C3: nothing after the cutoff reaches the features
# ---------------------------------------------------------------------------

def _with_refund_date(payments: pd.DataFrame) -> pd.DataFrame:
    """Data before v3 has no refund_date. Draw it by the rule of the spec, so that such data shows
    the leak and not just a missing column."""
    if "refund_date" in payments:
        return payments
    days = np.random.default_rng(SEED).integers(1, 15, len(payments))
    date = (pd.to_datetime(payments["payment_date"]) + pd.to_timedelta(days, "D")).dt.date
    return payments.assign(refund_date=date.where(payments["status"] == "refunded", None))


def _is_running(sessions):
    return (sessions["start_time"] < CUTOFF) & (sessions["end_time"] > CUTOFF)


def _is_late_refund(payments):
    return (pd.to_datetime(payments["payment_date"]) < CUTOFF) & (
        pd.to_datetime(payments["refund_date"]) >= CUTOFF
    )


def _sample(tables):
    """The first users by id, and all users with a refund on or after the cutoff (first 60)."""
    late = tables["payments"].loc[_is_late_refund(tables["payments"]), "user_id"]
    first = tables["users"]["user_id"].sort_values().iloc[:N_PLAYERS]
    return sorted({*first, *sorted(late.unique())[:60]})


def _only(tables, ids):
    return {
        name: t[t["user_id"].isin(ids)].reset_index(drop=True) if "user_id" in t else t
        for name, t in tables.items()
    }


def _generated():
    # Late refunds are rare, so payments are made for more users than sessions.
    users = make_users(hardcore=1_600, regular=2_800, casual=2_400, about_to_churn=1_200)
    games = generate_game_catalog(seed=SEED)
    tables = {
        "users": users,
        "session_logs": generate_session_logs(users.iloc[:N_PLAYERS], games, seed=SEED),
        "game_catalog": games,
        "subscription_events": generate_subscription_events(users, seed=SEED),
        "payments": _with_refund_date(generate_payments(users, seed=SEED)),
    }
    return _only(tables, _sample(tables))


def _from_build():
    missing = [t for t in RAW_TABLES if not (RAW_DIR / f"{t}.parquet").exists()]
    if missing:
        pytest.skip(f"no build: {RAW_DIR / missing[0]}.parquet is missing")
    tables = {t: pd.read_parquet(RAW_DIR / f"{t}.parquet") for t in RAW_TABLES if t != "session_logs"}
    tables["payments"] = _with_refund_date(tables["payments"])
    ids = _sample(tables)
    tables["session_logs"] = pd.read_parquet(
        RAW_DIR / "session_logs.parquet", filters=[("user_id", "in", ids)]
    )
    return _only(tables, ids)


@pytest.fixture(
    scope="module", params=["generated", pytest.param("build", marks=pytest.mark.data)]
)
def population(request, spark, tmp_path_factory):
    """(tables, {change: a function that returns the features after it}).

    The features of all changes are built side by side. A failure shows up in its own test.
    """
    tables = _generated() if request.param == "generated" else _from_build()
    folder = tmp_path_factory.mktemp(request.param)

    def features(number, change):
        changed = change(tables, np.random.default_rng(SEED))
        return _features(spark, folder / str(number), changed)

    changes = {"nothing": lambda tables, rng: tables, "before the cutoff": _change_earlier_rows}
    with ThreadPoolExecutor(N_PARALLEL) as pool:
        built = {name: pool.submit(features, i, change)
                 for i, (name, change) in enumerate((changes | CHANGES).items())}
    return tables, {name: future.result for name, future in built.items()}


def _other(values: pd.Series, rng) -> pd.Series:
    """Another value for every row."""
    if values.name == "exit_type":
        return values.map({"normal": "crash"}).fillna("normal")
    return values + rng.integers(1, 100, len(values))


def _after(tables, table):
    column = {"session_logs": "start_time", "payments": "payment_date",
              "subscription_events": "event_date"}[table]
    return pd.to_datetime(tables[table][column]) >= CUTOFF


def _change_later_rows(table):
    def change(tables, rng):
        t = tables[table].copy()
        rows = _after(tables, table)
        n = int(rows.sum())
        assert n >= 100
        if table == "session_logs":
            # The first ones start exactly at the cutoff.
            start = CUTOFF + pd.to_timedelta(np.maximum(rng.integers(-2_000, 40_000, n), 0), "min")
            t.loc[rows, "start_time"] = start
            t.loc[rows, "end_time"] = start + pd.to_timedelta(rng.integers(5, 700, n), "min")
            t.loc[rows, "game_id"] = rng.choice(tables["game_catalog"]["game_id"], n)
            for col in KNOWN_AT_THE_END:
                t.loc[rows, col] = _other(t.loc[rows, col], rng)
        elif table == "payments":
            t.loc[rows, "payment_date"] = CUTOFF_DAY
            t.loc[rows, "amount_usd"] += 1_000.0
            t.loc[rows, "status"] = rng.choice(["success", "failed", "refunded"], n)
            refunded = rows & (t["status"] == "refunded")
            t.loc[rows, "refund_date"] = None
            t.loc[refunded, "refund_date"] = CUTOFF_DAY + datetime.timedelta(days=3)
        else:
            t.loc[rows, "event_date"] = CUTOFF_DAY
            t.loc[rows, ["event_type", "from_tier", "to_tier"]] = ["downgrade", "ultimate", "free"]
        return tables | {table: t}
    return change


def _add_later_rows(table):
    """One new row for every user, on the cutoff day."""
    def change(tables, rng):
        ids = tables["users"]["user_id"].to_numpy()
        t = tables[table]
        new = t.iloc[rng.integers(0, len(t), len(ids))].assign(user_id=ids)
        if table == "session_logs":
            new["session_id"] = [f"S9{i:07d}" for i in range(len(ids))]
            new["start_time"] = CUTOFF + pd.to_timedelta(np.arange(len(ids)), "min")
            new["end_time"] = new["start_time"] + pd.Timedelta(hours=2)
        elif table == "payments":
            new = new.assign(payment_id=[f"PAY9{i:06d}" for i in range(len(ids))],
                             payment_date=CUTOFF_DAY, amount_usd=500.0, refund_date=None)
            new["status"] = np.resize(["success", "failed"], len(ids))
        else:
            new = new.assign(event_id=[f"SE9{i:05d}" for i in range(len(ids))],
                             event_date=CUTOFF_DAY, event_type="downgrade",
                             from_tier="ultimate", to_tier="free")
        return tables | {table: pd.concat([t, new], ignore_index=True)}
    return change


def _remove_later_rows(table):
    def change(tables, rng):
        rows = _after(tables, table)
        assert rows.sum() >= 100
        return tables | {table: tables[table][~rows]}
    return change


def _change_running_sessions(column):
    def change(tables, rng):
        s = tables["session_logs"].copy()
        rows = _is_running(s)
        assert rows.sum() >= MIN_RUNNING
        if column == "end_time":
            before = s.loc[rows, "end_time"]
            after = CUTOFF + pd.to_timedelta(rng.integers(1, 720 * 60, len(before)), "s")
            s.loc[rows, "end_time"] = after
            assert (s.loc[rows, "end_time"] != before).mean() > 0.9
        else:
            s.loc[rows, column] = _other(s.loc[rows, column], rng)
        return tables | {"session_logs": s}
    return change


def _move_late_refunds(tables, rng):
    p = tables["payments"].copy()
    rows = _is_late_refund(p)
    assert rows.sum() >= MIN_LATE_REFUNDS
    later = CUTOFF_DAY + datetime.timedelta(days=20)
    p.loc[rows, "refund_date"] = [CUTOFF_DAY if d != CUTOFF_DAY else later
                                  for d in pd.to_datetime(p.loc[rows, "refund_date"]).dt.date]
    return tables | {"payments": p}


def _undo_late_refunds(tables, rng):
    p = tables["payments"].copy()
    rows = _is_late_refund(p)
    assert rows.sum() >= MIN_LATE_REFUNDS
    p.loc[rows, "status"] = "success"
    p.loc[rows, "refund_date"] = None
    return tables | {"payments": p}


def _change_earlier_rows(tables, rng):
    """The control: this has to change features."""
    s = tables["session_logs"].copy()
    ended = s["end_time"].between(CUTOFF - pd.Timedelta(hours=3), CUTOFF, inclusive="left")
    s.loc[ended, "avg_fps"] += 1e-9
    p, e = tables["payments"].copy(), tables["subscription_events"].copy()
    last_day = CUTOFF_DAY - datetime.timedelta(days=1)
    p.loc[_after(tables, "payments"), "payment_date"] = last_day
    e.loc[_after(tables, "subscription_events"), "event_date"] = last_day
    return tables | {"session_logs": s, "payments": p, "subscription_events": e}


EVENT_TABLES = ("session_logs", "payments", "subscription_events")
CHANGES = {
    **{f"later {t} changed": _change_later_rows(t) for t in EVENT_TABLES},
    **{f"later {t} added": _add_later_rows(t) for t in EVENT_TABLES},
    **{f"later {t} removed": _remove_later_rows(t) for t in EVENT_TABLES},
    **{f"running sessions: {c}": _change_running_sessions(c)
       for c in (*KNOWN_AT_THE_END, "end_time")},
    "late refunds: refund_date": _move_late_refunds,
    "late refunds: not refunded": _undo_late_refunds,
}


def _changed_features(before: list[dict], after: list[dict]) -> dict[str, int]:
    """{feature: user-weeks that differ}. repr shows a float exactly and tells null from NaN."""
    assert len(before) == len(after)
    counts = {
        c: sum(repr(b[c]) != repr(a.get(c)) for b, a in zip(before, after)) for c in before[0]
    }
    return {c: n for c, n in counts.items() if n}


def test_c3_the_data_has_enough_cases(population):
    tables = population[0]
    running = _is_running(tables["session_logs"])
    assert running.sum() >= MIN_RUNNING
    assert _is_late_refund(tables["payments"]).sum() >= MIN_LATE_REFUNDS
    known_at_the_start = {"session_id", "user_id", "game_id", "start_time", "stream_resolution"}
    assert set(tables["session_logs"]) == {*known_at_the_start, "end_time", *KNOWN_AT_THE_END}


@pytest.mark.parametrize("change", CHANGES)
def test_c3_nothing_after_the_cutoff_reaches_the_features(population, change):
    _, features = population
    assert _changed_features(features["nothing"](), features[change]()) == {}


def test_c3_the_comparison_sees_a_change_before_the_cutoff(population):
    """Otherwise the tests above would prove nothing. Holds before v3 too."""
    _, features = population
    found = _changed_features(features["nothing"](), features["before the cutoff"]())
    assert {"avg_fps", "total_spend_last_4w", "tier_changes_count"} <= set(found)
    assert "avg_latency" not in found


def test_c4_quality_columns_come_from_ended_sessions(population):
    tables, features = population
    assert quality_differences(pd.DataFrame(features["nothing"]()), tables["session_logs"]) == {}


def test_medians_are_taken_over_all_active_users(population):
    """Holds before v3 too. Nobody is left out of the features, only out of the splits."""
    tables, features = population
    weekly = pd.DataFrame(features["nothing"]())
    assert len(weekly) == 4 * len(tables["users"])
    active = weekly[weekly["weekly_session_count"] > 0]
    for _, week in active.groupby("week_num"):
        for col in ("weekly_session_count", "total_playtime_min"):
            median = np.quantile(week[col], 0.5, method="inverted_cdf")
            assert (week[col] / week[f"{col}_norm"]).to_numpy() == pytest.approx(median)


# ---------------------------------------------------------------------------
# Edge cases of the spec, by hand
# ---------------------------------------------------------------------------

# (start, end) of each session. The n-th session of a user has the value n in every quality column
# and ends normally, except the last one, which crashes.
HAND_SESSIONS = {
    "ends_a_second_before": [("02-20 20:00", "02-20 21:00"), ("02-25 22:00", "02-25 23:59:59")],
    "ends_at_cutoff": [("02-20 20:00", "02-20 21:00"), ("02-25 22:00", "02-26 00:00")],
    "ends_a_second_later": [("02-20 20:00", "02-20 21:00"), ("02-25 22:00", "02-26 00:00:01")],
    "ends_an_hour_later": [("02-20 20:00", "02-20 21:00"), ("02-25 22:00", "02-26 01:00")],
    "only_running": [("02-14 20:00", "02-14 21:00"), ("02-25 23:00", "02-26 03:00")],
    "over_a_week_boundary": [("02-18 23:00", "02-19 02:00")],
    "running_at_the_later_cutoff": [("02-25 23:00", "02-26 03:00"), ("03-10 23:00", "03-11 01:00")],
    "ends_at_the_later_cutoff": [("03-05 20:00", "03-05 21:00"), ("03-10 22:00", "03-11 00:00")],
}
# (payment date, status, refund date), always 10 dollars.
HAND_PAYMENTS = {
    "refunded_before": ("02-20", "refunded", "02-25"),
    "refunded_on_the_cutoff_day": ("02-20", "refunded", "02-26"),
    "refunded_later": ("02-20", "refunded", "03-01"),
    "not_refunded": ("02-20", "success", None),
    "failed": ("02-20", "failed", None),
}
HAND_USERS = [*HAND_SESSIONS, *HAND_PAYMENTS]


def _hand_tables():
    sessions = [
        {
            "session_id": f"S{i:08d}", "user_id": user, "game_id": "G0001",
            "start_time": pd.Timestamp(f"2024-{start}"), "end_time": pd.Timestamp(f"2024-{end}"),
            "stream_resolution": "1080p",
            **{c: n for c in KNOWN_AT_THE_END},
            "exit_type": "crash" if n == len(HAND_SESSIONS[user]) else "normal",
        }
        for i, (user, n, start, end) in enumerate(
            (user, n, *session) for user, sessions in HAND_SESSIONS.items()
            for n, session in enumerate(sessions, start=1)
        )
    ]

    def date(day):
        return None if day is None else pd.Timestamp(f"2024-{day}").date()

    return {
        "users": pd.DataFrame({
            "user_id": HAND_USERS, "subscription_tier": "priority",
            "signup_date": datetime.date(2023, 6, 1),
        }),
        "session_logs": pd.DataFrame(sessions),
        "game_catalog": pd.DataFrame({"game_id": ["G0001"], "genre": ["RPG"]}),
        "subscription_events": pd.DataFrame(
            columns=["event_id", "user_id", "event_date", "event_type", "from_tier", "to_tier"]
        ),
        "payments": pd.DataFrame([
            {"payment_id": f"PAY{i:07d}", "user_id": user, "payment_date": date(paid),
             "amount_usd": 10.0, "payment_type": "in_app", "payment_method": "paypal",
             "status": status, "refund_date": date(refunded)}
            for i, (user, (paid, status, refunded)) in enumerate(HAND_PAYMENTS.items())
        ]),
    }


@pytest.fixture(scope="module")
def by_hand(spark, tmp_path_factory):
    """{first observation week: {(user, week_num): features}}"""
    folder = tmp_path_factory.mktemp("by_hand")
    return {
        first: {
            (r["user_id"], r["week_num"]): r
            for r in _features(spark, folder / str(first), _hand_tables(), Windows(first))
        }
        for first in (5, 7)
    }


@pytest.mark.parametrize(
    "user, week, mean, bad_exits",
    [
        ("ends_a_second_before", 4, 1.5, 0.5),  # counts; holds before v3 too
        ("ends_at_cutoff", 4, 1.0, 0.0),
        ("ends_a_second_later", 4, 1.0, 0.0),
        ("only_running", 3, 1.0, 0.0),  # holds before v3 too
        ("only_running", 4, None, None),
        ("over_a_week_boundary", 3, 1.0, 1.0),  # holds before v3 too
        ("over_a_week_boundary", 4, None, None),  # holds before v3 too
    ],
)
def test_quality_columns_at_the_edges(by_hand, user, week, mean, bad_exits):
    row = by_hand[5][user, week]
    assert {c: row[c] for c in QUALITY} == dict.fromkeys(QUALITY, mean) | {
        "crash_exit_ratio": bad_exits
    }


def test_no_feature_shows_what_ended_a_session_at_the_cutoff(by_hand):
    """The generator cuts a running session when the next one starts. If that is at the cutoff, the
    end time tells something about the prediction window. Same session, three end times."""
    cut, *longer = (
        [by_hand[5][user, week] | {"user_id": None} for week in range(1, 5)]
        for user in ("ends_at_cutoff", "ends_a_second_later", "ends_an_hour_later")
    )
    assert [_changed_features(cut, rows) for rows in longer] == [{}, {}]


def test_other_features_keep_the_running_session(by_hand):
    """Holds before v3 too: a week with only a running session is a week with a session."""
    row = by_hand[5]["only_running", 4]
    assert (row["weekly_session_count"], row["total_playtime_min"]) == (1, 60)
    assert (row["unique_games_played"], row["genre_entropy"]) == (1, 0)
    assert row["longest_inactive_days"] == 10  # 02-15 to 02-24


def test_quality_columns_follow_the_window(by_hand):
    """With observation weeks 7-10 the cutoff is 2024-03-11."""
    row = by_hand[7]["running_at_the_later_cutoff", 4]
    assert row["weekly_session_count"] == 1
    assert {row[c] for c in QUALITY} == {None}
    assert by_hand[7]["running_at_the_later_cutoff", 2]["avg_latency"] == 1.0


def test_only_the_cutoff_of_the_window_hides_a_session_that_ends_at_it(by_hand):
    """With observation weeks 7-10, 2024-03-11 00:00 does and 2024-02-26 00:00 does not."""
    at_the_cutoff = by_hand[7]["ends_at_the_later_cutoff", 4]
    assert (at_the_cutoff["avg_latency"], at_the_cutoff["crash_exit_ratio"]) == (1.0, 0.0)
    earlier = by_hand[7]["ends_at_cutoff", 2]
    assert (earlier["avg_latency"], earlier["crash_exit_ratio"]) == (1.5, 0.5)


@pytest.mark.parametrize(
    "user, first_week, counts_as",
    [
        ("refunded_before", 5, "refunded"),  # holds before v3 too
        ("refunded_on_the_cutoff_day", 5, "success"),
        ("refunded_later", 5, "success"),
        ("refunded_later", 7, "refunded"),  # 03-01 is before that cutoff; holds before v3 too
        ("not_refunded", 5, "success"),  # holds before v3 too
        ("failed", 5, "failed"),  # holds before v3 too
    ],
)
def test_a_refund_counts_from_its_own_date(by_hand, user, first_week, counts_as):
    since_payment = {5: 6, 7: 20}[first_week]
    paid = counts_as == "success"
    for week in range(1, 5):
        row = by_hand[first_week][user, week]
        assert {c: row[c] for c in (
            "total_spend_last_4w", "days_since_last_payment", "refund_count",
            "failed_payment_count", "payment_count_last_4w",
        )} == {
            "total_spend_last_4w": 10.0 if paid else 0.0,
            "days_since_last_payment": since_payment if paid else None,
            "refund_count": int(counts_as == "refunded"),
            "failed_payment_count": int(counts_as == "failed"),
            "payment_count_last_4w": 1,
        }


def test_payments_without_refund_date_are_refused(tmp_path):
    """In a process of its own, because the pipeline stops the Spark session it uses."""
    tables = _hand_tables()
    tables["payments"] = tables["payments"].drop(columns="refund_date")
    for name in RAW_TABLES:
        _write(tables[name], tmp_path / f"{name}.parquet")
    output = tmp_path / "weekly_features.parquet"
    conf = "--conf spark.sql.shuffle.partitions=1 --conf spark.ui.enabled=false pyspark-shell"
    done = subprocess.run(
        [sys.executable, "-m", "src.feature_engineering.pipeline",
         "--input-dir", str(tmp_path), "--output-path", str(output)],
        cwd=REPO_ROOT, env=os.environ | {"PYTHONPATH": str(REPO_ROOT), "PYSPARK_SUBMIT_ARGS": conf},
        capture_output=True, text=True, timeout=300,
    )
    assert not output.exists(), "features were built from payments without refund_date"
    assert done.returncode != 0
    printed = done.stdout + done.stderr
    # Not a line of source code in a traceback, and not Spark's own complaint about a column.
    assert [line for line in printed.splitlines()
            if "refund_date" in line and not line.startswith(" ")]
    assert "UNRESOLVED_COLUMN" not in printed


@pytest.mark.parametrize("case", INCOMPLETE_BUILDS)
def test_the_spark_tests_do_not_skip_a_named_build(tmp_path, case):
    folder = tmp_path / "v3_tpyo"
    done = collect_with_build("tests/test_v3_features_spark.py", folder, INCOMPLETE_BUILDS[case])
    assert done.returncode != 0
    assert f"GFN_DATA_DIR={folder}: no complete build" in done.stdout
    if case == "one table missing":  # with that table the same folder is accepted
        assert collect_with_build("tests/test_v3_features_spark.py", folder, "").returncode == 0
