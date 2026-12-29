"""The rules of data version v3 as plain pandas checks, and proof on hand-built input that they work.

`tasks/next-data-version/spec.md` is the source. The other tests/test_v3_*.py files apply these
checks to generated populations and to a whole build. Nothing here calls the project's feature,
label or validator code. Each check returns what is wrong, so an empty result means the rule holds.

The tests in this file try the checks on small correct and incorrect input. They say nothing about
the project's code and pass before and after the change.

A comparison with a missing value is always false, so a check that looks for what is wrong would count
it as correct. Where a criterion needs the value, the check asks for it.
"""

import os
import subprocess
import sys
from functools import cache

import numpy as np
import pandas as pd
import pytest

SEED = 7  # 42 is the real dataset, 1001 and 1002 are used up
OBS_START = pd.Timestamp("2024-01-29")
CUTOFF = pd.Timestamp("2024-02-26")
DATA_START = pd.Timestamp("2024-01-01")
SECOND_HALF = pd.Timestamp("2024-02-12")  # day 42 of 84
LAST_THIRD = pd.Timestamp("2024-02-26")  # day 56 of 84
LAST_DAY = pd.Timestamp("2024-03-24")

SPLITS = ("train", "val", "test")
TIERS = ["free", "priority", "ultimate"]
STAYING = ["hardcore", "regular", "casual"]
QUALITY = {  # weekly feature: raw column it is the mean of
    "avg_latency": "avg_latency_ms",
    "avg_fps": "avg_fps",
    "frame_drop_rate": "total_frame_drops",
    "disconnect_rate": "disconnect_count",
    "avg_bitrate": "avg_bitrate_mbps",
    "avg_jitter": "avg_jitter_ms",
    "packet_loss_avg": "packet_loss_rate",
    "crash_exit_ratio": "bad_exit",
}
# configs/data_design.md, "User Personas"
TIER_SHARES = {
    "hardcore": [0.05, 0.35, 0.60],
    "regular": [0.20, 0.55, 0.25],
    "casual": [0.70, 0.25, 0.05],
    "about_to_churn": [0.50, 0.35, 0.15],
}


# ---------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------

def make_users(**n_by_persona: int) -> pd.DataFrame:
    """Users in random persona order, with the tier shares of the design."""
    rng = np.random.default_rng(SEED)
    persona = rng.permutation(np.repeat(list(n_by_persona), list(n_by_persona.values())))
    signup = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, len(persona)), "D")
    return pd.DataFrame({
        "user_id": [f"U{i:06d}" for i in range(1, len(persona) + 1)],
        "signup_date": signup.date,
        "subscription_tier": [str(rng.choice(TIERS, p=TIER_SHARES[p])) for p in persona],
        "persona": persona.astype(object),
    })


@cache
def session_population() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(users, sessions). Many casual users, because they have the fewest sessions for C6 (d)."""
    from src.data_generation.generate_game_catalog import generate_game_catalog
    from src.data_generation.generate_session_logs import generate_session_logs

    users = make_users(hardcore=100, regular=200, casual=900, about_to_churn=300)
    return users, generate_session_logs(users, generate_game_catalog(seed=SEED), seed=SEED)


# ---------------------------------------------------------------------------
# A whole build
# ---------------------------------------------------------------------------

RAW_TABLES = ("users", "session_logs", "game_catalog", "subscription_events", "payments")


def missing_build_files() -> list[str]:
    """Files that the build of src/paths.py should have and has not.

    Without GFN_DATA_DIR that is a reason to skip, e.g. in CI, where data is never generated. With it,
    it is an error: whoever names a build wants it checked, and a mistyped folder must not look like
    a passed run. tests/test_data_invariants.py does the same.
    """
    from src.paths import PROCESSED_DIR, RAW_DIR

    files = [*(RAW_DIR / f"{t}.parquet" for t in RAW_TABLES),
             PROCESSED_DIR / "weekly_features.parquet",
             *(PROCESSED_DIR / f"xgboost_{s}.parquet" for s in SPLITS),
             *(PROCESSED_DIR / f"lstm_{s}.npz" for s in SPLITS)]
    missing = [str(f) for f in files if not f.exists()]
    named = os.environ.get("GFN_DATA_DIR")
    if named and missing:
        raise FileNotFoundError(
            f"GFN_DATA_DIR={named}: no complete build, {len(missing)} of {len(files)} files are "
            f"missing, first {missing[0]}"
        )
    return missing


INCOMPLETE_BUILDS = {"mistyped folder": None, "one table missing": "game_catalog"}


def collect_with_build(test_file: str, folder, without: str | None) -> subprocess.CompletedProcess:
    """Collect a test file in a new process with GFN_DATA_DIR=folder, without running its tests.

    The folder gets an empty file for everything a build has, except the table `without`. If that is
    None, the folder does not even exist.
    """
    from src.paths import REPO_ROOT

    if without is not None:
        names = [f"raw/{t}.parquet" for t in RAW_TABLES if t != without]
        names += ["processed/weekly_features.parquet"]
        names += [f"processed/{n}" for s in SPLITS for n in (f"xgboost_{s}.parquet", f"lstm_{s}.npz")]
        for name in names:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).touch()
    return subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", test_file],
        cwd=REPO_ROOT, env=os.environ | {"GFN_DATA_DIR": str(folder)}, capture_output=True, text=True,
    )


# ---------------------------------------------------------------------------
# C4: quality columns
# ---------------------------------------------------------------------------

def quality_by_week(sessions: pd.DataFrame) -> pd.DataFrame:
    """The eight columns per (user_id, week_num), from sessions that ended before the cutoff.

    Not at the cutoff: a session that starts at that moment may have ended it.
    """
    start, end = sessions["start_time"], sessions["end_time"]
    ended = sessions[(start >= OBS_START) & (start < CUTOFF) & (end < CUTOFF)]
    ended = ended.assign(
        week_num=(ended["start_time"] - OBS_START).dt.days // 7 + 1,
        bad_exit=ended["exit_type"].isin(["crash", "disconnect", "timeout"]).astype(float),
    )
    means = ended.groupby(["user_id", "week_num"])[list(QUALITY.values())].mean()
    means.columns = list(QUALITY)
    return means


def quality_differences(weekly: pd.DataFrame, sessions: pd.DataFrame) -> dict[str, str]:
    actual = weekly.set_index(["user_id", "week_num"])[list(QUALITY)].astype(float)
    expected = quality_by_week(sessions)
    lost = expected.index.difference(actual.index)
    problems = {"rows": f"{len(lost)} user-weeks missing"} if len(lost) else {}
    has_ended = actual.index.isin(expected.index)
    expected = expected.reindex(actual.index)
    for col in QUALITY:
        is_null = actual[col].isna()
        nulls = int((is_null == has_ended).sum())
        equal = (actual[col] - expected[col]).abs() <= 1e-9  # false if the raw values are missing
        values = int((has_ended & ~is_null & ~equal).sum())
        if nulls or values:
            problems[col] = f"{values} user-weeks with another value, {nulls} with a wrong null"
    return problems


# ---------------------------------------------------------------------------
# C5: predicted users
# ---------------------------------------------------------------------------

def users_with_session(sessions: pd.DataFrame, first, end) -> set[str]:
    start = sessions["start_time"]
    in_window = (start >= pd.Timestamp(first)) & (start < pd.Timestamp(end))
    return set(sessions.loc[in_window, "user_id"])


def predicted_users(sessions: pd.DataFrame, cutoff: pd.Timestamp = CUTOFF) -> set[str]:
    return users_with_session(sessions, cutoff - pd.Timedelta(days=14), cutoff)


def split_users(processed_dir) -> dict[str, dict[str, list[str]]]:
    """{format: {split: user ids}} as saved."""
    users = {"XGBoost": {}, "LSTM": {}}
    for s in SPLITS:
        xgb = pd.read_parquet(processed_dir / f"xgboost_{s}.parquet", columns=["churn"])
        users["XGBoost"][s] = list(xgb.index)
        with np.load(processed_dir / f"lstm_{s}.npz", allow_pickle=True) as npz:
            users["LSTM"][s] = [str(u) for u in npz["user_ids"]]
    return users


def split_problems(users: dict[str, dict[str, list[str]]], expected: set[str]) -> dict[str, str]:
    problems = {}
    for fmt, by_split in users.items():
        ids = [u for s in SPLITS for u in by_split[s]]
        found = set(ids)
        if len(ids) != len(found):
            problems[f"{fmt}: twice"] = f"{len(ids) - len(found)} rows"
        if found - expected:
            problems[f"{fmt}: should not be predicted"] = f"{len(found - expected)} users"
        if expected - found:
            problems[f"{fmt}: missing"] = f"{len(expected - found)} users"
    for s in SPLITS:
        if set(users["XGBoost"][s]) != set(users["LSTM"][s]):
            problems[f"{s}: formats"] = "other users in XGBoost than in LSTM"
    return problems


# ---------------------------------------------------------------------------
# C6: sessions in order
# ---------------------------------------------------------------------------

def in_time_order(sessions: pd.DataFrame) -> pd.DataFrame:
    """Sorted by user and start, with the next start of the same user (NaT for the last one)."""
    s = sessions.sort_values(["user_id", "start_time", "session_id"]).reset_index(drop=True)
    s["next_start"] = s.groupby("user_id")["start_time"].shift(-1)
    return s


# A session without a start has no place in the order, so it breaks all three rules.

def overlapping(ordered: pd.DataFrame) -> pd.DataFrame:
    """Without an end time, nobody can say that it ended before the next one started."""
    start, end, next_start = (ordered[c] for c in ("start_time", "end_time", "next_start"))
    return ordered[start.isna() | (next_start < end) | (next_start.notna() & end.isna())]


def too_close(ordered: pd.DataFrame) -> pd.DataFrame:
    start = ordered["start_time"]
    return ordered[start.isna() | (ordered["next_start"] - start < pd.Timedelta(minutes=5))]


def ids_out_of_order(ordered: pd.DataFrame) -> pd.DataFrame:
    number = ordered["session_id"].str.lstrip("S").astype(int)
    return ordered[
        ordered["start_time"].isna() | (number.groupby(ordered["user_id"]).diff() <= 0)
    ]


def wait_after_bad_session(ordered: pd.DataFrame, users: pd.DataFrame) -> pd.Series:
    """C6 (d) per persona: mean start-to-start time after a bad exit, divided by a normal one."""
    exit_kind = ordered["exit_type"].map(
        {"crash": "bad", "disconnect": "bad", "normal": "normal"}
    )
    persona = ordered["user_id"].map(users.set_index("user_id")["persona"])
    wait = (ordered["next_start"] - ordered["start_time"]).dt.total_seconds()
    mean = wait.groupby([persona, exit_kind]).mean().unstack()
    return (mean["bad"] / mean["normal"]).loc[STAYING]


# ---------------------------------------------------------------------------
# C7: subscription events
# ---------------------------------------------------------------------------

EVENT_RULES = (
    # New in v3
    "first from_tier is the tier in users",
    "from_tier is the to_tier before it",
    "nothing on or after the day of a cancel",
    "downgrade later than the upgrade",
    "renewal first on the day of a change",
    # As before
    "tiers fit the kind of event",
    "on a day possible for its kind",  # so an event without a date breaks this rule
    "at most one event of each kind",
)


def event_violations(events: pd.DataFrame, users: pd.DataFrame) -> dict[str, list[str]]:
    """{rule: users that break it}, in the order (event_date, event_id)."""
    e = events.assign(
        event_date=pd.to_datetime(events["event_date"]),
        number=events["event_id"].str.lstrip("SE").astype(int),
    ).sort_values(["user_id", "event_date", "number"])
    by_user = e.groupby("user_id")
    first = by_user.cumcount() == 0
    previous_tier, previous_type = by_user["to_tier"].shift(), by_user["event_type"].shift()
    own_tier = e["user_id"].map(users.set_index("user_id")["subscription_tier"])

    kind, day = e["event_type"], e["event_date"]

    def date_of(wanted):
        return day.where(kind == wanted).groupby(e["user_id"]).transform("min")

    level = {t: i for i, t in enumerate(TIERS)}
    step = e["to_tier"].map(level) - e["from_tier"].map(level)
    tiers_fit = (
        ((kind == "renew") & (step == 0)) | ((kind == "upgrade") & (step > 0))
        | ((kind == "downgrade") & (step < 0))
        | ((kind == "cancel") & e["to_tier"].isna() & e["from_tier"].isin(TIERS))
    )
    earliest = kind.map({"downgrade": SECOND_HALF, "cancel": LAST_THIRD}).fillna(DATA_START)
    broken = dict(zip(EVENT_RULES, (
        first & (e["from_tier"] != own_tier),
        ~first & (previous_type != "cancel") & (e["from_tier"] != previous_tier),
        (kind != "cancel") & (day >= date_of("cancel")),
        (kind == "downgrade") & (day <= date_of("upgrade")),
        (kind == "renew") & (day == by_user["event_date"].shift()),
        ~tiers_fit,
        day.isna() | (day < earliest) | (day > LAST_DAY),
        e.duplicated(["user_id", "event_type"], keep=False),
    ), strict=True))
    return {rule: sorted(set(e.loc[rows, "user_id"])) for rule, rows in broken.items()}


# ---------------------------------------------------------------------------
# C8: payments
# ---------------------------------------------------------------------------

def third_payment_shares(payments: pd.DataFrame, users: pd.DataFrame) -> dict[str, float]:
    """Share of paying users with a monthly payment in March, the third month."""
    monthly = payments[payments["payment_type"] == "subscription"]
    march = monthly[pd.to_datetime(monthly["payment_date"]).dt.month == 3]
    paying = users[users["subscription_tier"] != "free"]
    has_third = paying["user_id"].isin(march["user_id"])
    leaving = paying["persona"] == "about_to_churn"
    return {"about_to_churn": has_third[leaving].mean(), "others": has_third[~leaving].mean()}


def refund_date_problems(payments: pd.DataFrame) -> dict[str, int | str]:
    if "refund_date" not in payments:
        return {"refund_date": "payments has no such column"}
    refund_date = pd.to_datetime(payments["refund_date"])
    days = (refund_date - pd.to_datetime(payments["payment_date"])).dt.days
    refunded, has_date = payments["status"] == "refunded", refund_date.notna()
    problems = {
        "refunded without a date": int((refunded & ~has_date).sum()),
        "date without a refund": int((~refunded & has_date).sum()),
        "not 1 to 14 days after the payment": int((has_date & ~days.between(1, 14)).sum()),
    }
    return {name: n for name, n in problems.items() if n}


# ---------------------------------------------------------------------------
# The checks on hand-built input
# ---------------------------------------------------------------------------

def _sessions(*rows) -> pd.DataFrame:
    """(user, start, end[, exit type]) per session. Ids follow the order given."""
    return pd.DataFrame([
        {
            "session_id": f"S{i:08d}", "user_id": user, "start_time": pd.Timestamp(start),
            "end_time": pd.Timestamp(end), "exit_type": (*rest, "normal")[0],
            **{raw: 10.0 * i for raw in QUALITY.values() if raw != "bad_exit"},
        }
        for i, (user, start, end, *rest) in enumerate(rows, start=1)
    ])


def test_quality_uses_only_ended_sessions():
    sessions = _sessions(
        ("a", "2024-02-20 20:00", "2024-02-20 21:00"),
        ("a", "2024-02-25 21:00", "2024-02-25 23:59:59", "crash"),
        ("a", "2024-02-25 22:00", "2024-02-26 00:00", "crash"),  # ends exactly at the cutoff
        ("a", "2024-02-25 23:00", "2024-02-26 00:01"),
        ("b", "2024-02-25 23:00", "2024-02-26 01:00"),  # the only one of its week
        ("b", "2024-02-18 23:00", "2024-02-19 01:00"),  # belongs to the week it starts in
        ("b", "2024-02-26 00:00", "2024-02-26 01:00"),
    )
    means = quality_by_week(sessions)
    assert list(means.index) == [("a", 4), ("b", 3)]
    assert means.loc[("a", 4), "avg_latency"] == 15
    assert means.loc[("a", 4), "crash_exit_ratio"] == 0.5

    weekly = means.reindex(pd.MultiIndex.from_product([["a", "b"], [1, 2, 3, 4]],
                                                      names=["user_id", "week_num"])).reset_index()
    assert quality_differences(weekly, sessions) == {}
    weekly.loc[3, "avg_fps"] += 1e-6
    weekly.loc[7, "avg_jitter"] = 0.0
    assert set(quality_differences(weekly, sessions)) == {"avg_fps", "avg_jitter"}


def test_predicted_users_at_the_boundaries():
    starts = {
        "before": "2024-02-11 23:59:59", "first": "2024-02-12 00:00", "last": "2024-02-25 23:59",
        "cutoff": "2024-02-26 00:00",
    }
    sessions = _sessions(*((user, start, "2024-02-27") for user, start in starts.items()))
    assert predicted_users(sessions) == {"first", "last"}


def test_split_check():
    good = {"train": ["a", "b"], "val": ["c"], "test": ["d"]}
    assert split_problems({"XGBoost": good, "LSTM": good}, set("abcd")) == {}
    assert split_problems({"XGBoost": good, "LSTM": good}, set("abce")).keys() == {
        "XGBoost: should not be predicted", "LSTM: should not be predicted",
        "XGBoost: missing", "LSTM: missing",
    }
    twice = good | {"val": ["c", "a"]}
    assert "LSTM: twice" in split_problems({"XGBoost": good, "LSTM": twice}, set("abcd"))


def test_session_order_checks():
    good = in_time_order(_sessions(
        ("a", "2024-01-01 10:00", "2024-01-01 10:05"),
        ("a", "2024-01-01 10:05", "2024-01-01 12:00"),  # starts when the one before it ends
        ("b", "2024-01-01 10:01", "2024-01-01 11:00"),  # another user may overlap
    ))
    for check in (overlapping, too_close, ids_out_of_order):
        assert check(good).empty
    bad = in_time_order(_sessions(
        ("a", "2024-01-01 10:04", "2024-01-01 12:00"),
        ("a", "2024-01-01 10:00", "2024-01-01 10:05"),
    ))
    for check in (overlapping, too_close, ids_out_of_order):
        assert len(check(bad)) == 1


def test_wait_after_a_bad_session():
    rows, users = [], []
    for user in STAYING:
        users.append({"user_id": user, "persona": user})
        for start, exit_type in (("01-01", "normal"), ("01-02", "crash"), ("01-05", "timeout"),
                                 ("01-06", "normal"), ("01-07", "disconnect"), ("01-10", "crash")):
            rows.append((user, f"2024-{start}", f"2024-{start} 01:00", exit_type))
    ratio = wait_after_bad_session(in_time_order(_sessions(*rows)), pd.DataFrame(users))
    assert ratio.to_dict() == dict.fromkeys(STAYING, 3.0)


def _events(*rows) -> pd.DataFrame:
    """(date or None, type, from, to) of user a, who starts on the priority tier."""
    return pd.DataFrame([
        {"event_id": f"SE{i:06d}", "user_id": "a", "event_date": day and pd.Timestamp(day).date(),
         "event_type": kind, "from_tier": from_tier, "to_tier": to_tier}
        for i, (day, kind, from_tier, to_tier) in enumerate(rows, start=1)
    ])


UPGRADE = ("2024-02-20", "upgrade", "priority", "ultimate")
DOWNGRADE = ("2024-02-21", "downgrade", "ultimate", "free")


@pytest.mark.parametrize(
    "rows, broken",
    [
        # The renewal comes first on the day of the upgrade; the cancel comes a day later.
        ([("2024-02-20", "renew", "priority", "priority"), UPGRADE, DOWNGRADE,
          ("2024-02-26", "cancel", "free", None)], set()),
        ([UPGRADE, ("2024-02-21", "renew", "ultimate", "ultimate")], set()),
        ([("2024-03-24", "upgrade", "priority", "ultimate")], set()),
        ([UPGRADE, ("2024-02-21", "renew", "priority", "priority")],
         {"from_tier is the to_tier before it"}),
        ([UPGRADE, ("2024-02-20", "renew", "ultimate", "ultimate")],
         {"renewal first on the day of a change"}),
        ([("2024-02-19", "downgrade", "ultimate", "free"), UPGRADE],
         {"first from_tier is the tier in users", "from_tier is the to_tier before it",
          "downgrade later than the upgrade"}),
        ([UPGRADE, ("2024-02-20", "downgrade", "ultimate", "free")],
         {"downgrade later than the upgrade"}),
        ([("2024-02-27", "renew", "priority", "priority"),
          ("2024-02-27", "cancel", "priority", None)], {"nothing on or after the day of a cancel"}),
        ([("2024-02-25", "cancel", "priority", None)],
         {"on a day possible for its kind"}),
        ([("2024-02-27", "upgrade", "priority", "free")], {"tiers fit the kind of event"}),
        ([UPGRADE, ("2024-02-22", "upgrade", "ultimate", "ultimate")],
         {"tiers fit the kind of event", "at most one event of each kind"}),
    ],
)
def test_event_rules(rows, broken):
    users = pd.DataFrame({"user_id": ["a"], "subscription_tier": ["priority"]})
    found = event_violations(_events(*rows), users)
    assert set(found) == set(EVENT_RULES)
    assert {rule for rule, who in found.items() if who} == broken


@pytest.mark.parametrize(
    "event",
    [("renew", "priority", "priority"), ("upgrade", "priority", "ultimate"),
     ("downgrade", "priority", "free"), ("cancel", "priority", None)],
    ids=lambda event: event[0],
)
def test_an_event_without_a_date_breaks_a_rule(event):
    """Every comparison with a missing date is false, so it has to be asked for."""
    users = pd.DataFrame({"user_id": ["a"], "subscription_tier": ["priority"]})
    dated = ("2024-01-02", "renew", "priority", "priority")
    for others in ([], [dated] if event[0] != "renew" else []):
        found = event_violations(_events(*others, (None, *event)), users)
        assert {rule for rule, who in found.items() if who} == {"on a day possible for its kind"}


def test_sessions_without_a_time_are_not_in_order():
    rows = [("a", "2024-01-01 10:00", "2024-01-01 11:00"),
            ("a", "2024-01-02 10:00", "2024-01-02 11:00"),
            ("a", "2024-01-03 10:00", "2024-01-03 11:00")]
    checks = (overlapping, too_close, ids_out_of_order)
    assert [len(check(in_time_order(_sessions(*rows)))) for check in checks] == [0, 0, 0]

    no_end = [rows[0], ("a", "2024-01-02 10:00", None), rows[2]]
    assert [len(check(in_time_order(_sessions(*no_end)))) for check in checks] == [1, 0, 0]
    no_start = [*rows[:2], ("a", None, "2024-01-03 11:00")]
    assert [len(check(in_time_order(_sessions(*no_start)))) for check in checks] == [1, 1, 1]


def test_quality_columns_of_an_ended_session_without_values():
    """C4: null exactly where no session ended. Here one ended, so neither null nor 0 is right."""
    sessions = _sessions(("a", "2024-02-20 20:00", "2024-02-20 21:00")).assign(avg_fps=np.nan)
    weekly = quality_by_week(sessions).reset_index()
    assert set(quality_differences(weekly, sessions)) == {"avg_fps"}
    assert set(quality_differences(weekly.assign(avg_fps=0.0), sessions)) == {"avg_fps"}


def test_refund_checks_with_a_missing_payment_date():
    payments = pd.DataFrame({"payment_date": [None, None], "status": ["refunded", "success"],
                             "refund_date": ["2024-02-03", "2024-02-03"]})
    assert refund_date_problems(payments) == {
        "date without a refund": 1, "not 1 to 14 days after the payment": 2,
    }


def test_payment_checks():
    users = pd.DataFrame({
        "user_id": list("abcd"), "subscription_tier": ["priority", "ultimate", "priority", "free"],
        "persona": ["about_to_churn", "about_to_churn", "regular", "casual"],
    })
    payments = pd.DataFrame(
        [("a", "2024-03-02", "subscription", "success", None),
         ("b", "2024-02-02", "subscription", "refunded", "2024-02-03"),
         ("b", "2024-03-05", "in_app", "refunded", "2024-03-19"),
         ("c", "2024-03-06", "subscription", "failed", None)],
        columns=["user_id", "payment_date", "payment_type", "status", "refund_date"],
    )
    assert third_payment_shares(payments, users) == {"about_to_churn": 0.5, "others": 1.0}
    assert refund_date_problems(payments) == {}
    assert refund_date_problems(payments.drop(columns="refund_date"))
    payments["refund_date"] = ["2024-03-03", None, "2024-03-20", None]
    assert refund_date_problems(payments) == {
        "refunded without a date": 1, "date without a refund": 1,
        "not 1 to 14 days after the payment": 1,
    }
