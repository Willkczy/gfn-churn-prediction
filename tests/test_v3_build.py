"""C4 to C8 of tasks/next-data-version/acceptance.md on a whole build: `raw/` and `processed/`.

The folder comes from src/paths.py, so `GFN_DATA_DIR=<build>` checks that build. On v2.1 data these
tests fail, except the ones on rules that did not change. Everything expected is counted from the
raw tables with the checks in tests/test_v3_rules.py.
"""

import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.paths import PROCESSED_DIR, RAW_DIR
from tests.test_v3_rules import (
    EVENT_RULES,
    QUALITY,
    SPLITS,
    STAYING,
    event_violations,
    ids_out_of_order,
    in_time_order,
    overlapping,
    predicted_users,
    quality_differences,
    refund_date_problems,
    split_problems,
    split_users,
    third_payment_shares,
    too_close,
    wait_after_bad_session,
)

RAW = [RAW_DIR / f"{t}.parquet"
       for t in ("users", "session_logs", "subscription_events", "payments")]
PROCESSED = [PROCESSED_DIR / "weekly_features.parquet",
             *(PROCESSED_DIR / f"xgboost_{s}.parquet" for s in SPLITS),
             *(PROCESSED_DIR / f"lstm_{s}.npz" for s in SPLITS)]
MISSING = [str(p) for p in RAW + PROCESSED if not p.exists()]

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(bool(MISSING), reason=f"no complete build, missing: {MISSING[:1]}"),
]


@pytest.fixture(scope="module")
def users():
    return pd.read_parquet(RAW_DIR / "users.parquet")


@pytest.fixture(scope="module")
def ordered():
    """All sessions, by user and start time."""
    raw_quality = [raw for raw in QUALITY.values() if raw != "bad_exit"]
    return in_time_order(pd.read_parquet(
        RAW_DIR / "session_logs.parquet",
        columns=["session_id", "user_id", "start_time", "end_time", "exit_type", *raw_quality],
    ))


@pytest.fixture(scope="module")
def weekly():
    return pd.read_parquet(PROCESSED_DIR / "weekly_features.parquet",
                           columns=["user_id", "week_num", *QUALITY])


@pytest.fixture(scope="module")
def payments():
    return pd.read_parquet(RAW_DIR / "payments.parquet")


@pytest.fixture(scope="module")
def broken_event_rules(users):
    return event_violations(pd.read_parquet(RAW_DIR / "subscription_events.parquet"), users)


def test_c4_quality_columns_come_from_ended_sessions(weekly, ordered):
    assert quality_differences(weekly, ordered) == {}


def test_weekly_features_keep_all_users(weekly, users):
    """Holds before v3 too: only the splits leave users out, not the weekly features."""
    assert set(weekly["user_id"]) == set(users["user_id"])
    assert len(weekly) == 4 * len(users)


def test_c5_splits_hold_exactly_the_predicted_users(ordered):
    assert split_problems(split_users(PROCESSED_DIR), predicted_users(ordered)) == {}


@pytest.mark.parametrize("check", [overlapping, too_close, ids_out_of_order])
def test_c6_sessions_are_in_order(ordered, check):
    wrong = check(ordered)
    assert len(wrong) == 0, f"{len(wrong):,} of {len(ordered):,} sessions"


@pytest.mark.parametrize("persona", STAYING)
def test_c6_a_bad_session_delays_the_next_one(ordered, users, persona):
    assert wait_after_bad_session(ordered, users)[persona] > 1.20


@pytest.mark.parametrize("rule", EVENT_RULES)
def test_c7_subscription_events_are_possible(broken_event_rules, rule):
    who = broken_event_rules[rule]
    assert len(who) == 0, f"{len(who):,} users, first {who[:3]}"


def test_c8_half_of_the_leaving_users_skip_the_third_payment(payments, users):
    assert 0.45 <= third_payment_shares(payments, users)["about_to_churn"] <= 0.55


def test_c8_everybody_else_has_the_third_payment(payments, users):
    """Holds before v3 too."""
    assert third_payment_shares(payments, users)["others"] == 1.0


def test_c8_refund_dates(payments):
    assert refund_date_problems(payments) == {}


def test_c8_refund_date_has_the_type_of_the_payment_date():
    types = {f.name: f.type for f in pq.read_schema(RAW_DIR / "payments.parquet")}
    assert types.get("refund_date") == types["payment_date"]
