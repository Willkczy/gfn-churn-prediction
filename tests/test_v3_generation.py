"""C6 to C9 of tasks/next-data-version/acceptance.md on generated populations, without a build.

Everything uses generator seed 7, except C9, which compares users, catalog, payments, hot weeks and
decay profiles with v2 and therefore needs seed 42. No sessions are generated with seed 42 here:
nobody may look at the real dataset before it is built.
"""

import base64
import hashlib
import zlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.data_generation.generate_game_catalog import generate_game_catalog
from src.data_generation.generate_payments import generate_payments
from src.data_generation.generate_session_logs import _generate_hot_weeks, draw_decay_profiles
from src.data_generation.generate_subscription_events import generate_subscription_events
from src.data_generation.generate_users import generate_users
from tests.test_v3_rules import (
    DATA_START,
    EVENT_RULES,
    LAST_DAY,
    SEED,
    STAYING,
    event_violations,
    ids_out_of_order,
    in_time_order,
    make_users,
    overlapping,
    refund_date_problems,
    session_population,
    third_payment_shares,
    too_close,
    wait_after_bad_session,
)

# ---------------------------------------------------------------------------
# C6: sessions
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ordered():
    return in_time_order(session_population()[1])


@pytest.mark.parametrize("check", [overlapping, too_close, ids_out_of_order])
def test_c6_sessions_are_in_order(ordered, check):
    wrong = check(ordered)
    assert len(wrong) == 0, f"{len(wrong):,} of {len(ordered):,} sessions"


@pytest.mark.parametrize("persona", STAYING)
def test_c6_a_bad_session_delays_the_next_one(ordered, persona):
    """A correct generator gives about 1.33 here, with a standard error of 0.03 or less."""
    assert wait_after_bad_session(ordered, session_population()[0])[persona] > 1.20


def test_a_session_cut_short_loses_frame_drops_in_proportion(ordered):
    """Sessions of users who stay drop 0.1-2% of their frames, and 'normal' means that nothing
    but the start of the next session can have shortened them. So the rate must stay in that range."""
    users = session_population()[0].set_index("user_id")["persona"]
    cut = ordered[(ordered["end_time"] == ordered["next_start"])
                  & (ordered["exit_type"] == "normal")
                  & (ordered["user_id"].map(users) != "about_to_churn")]
    assert len(cut) >= 100, "no sessions that end when the next one starts"
    seconds = (cut["end_time"] - cut["start_time"]).dt.total_seconds()
    # avg_fps is rounded to 0.1 and the counts are rounded down, at most twice.
    most = 0.02 * (cut["avg_fps"] + 0.05) * seconds
    least = 0.001 * (cut["avg_fps"] - 0.05) * seconds - 3
    assert (cut["total_frame_drops"] <= most).all()
    assert (cut["total_frame_drops"] >= least).all()


def test_one_percent_of_the_sessions_start_at_night(ordered):
    """Holds before v3 too. The noise moves to another step, it does not disappear."""
    assert 0.007 < (ordered["start_time"].dt.hour < 5).mean() < 0.013


# ---------------------------------------------------------------------------
# C7: subscription events
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def events():
    """(users, events). Enough users for a few dozen of every rare coincidence of dates."""
    users = make_users(regular=12_000, casual=5_000, about_to_churn=10_000)
    e = generate_subscription_events(users, seed=SEED)
    return users, e.assign(event_date=pd.to_datetime(e["event_date"]))


@pytest.fixture(scope="module")
def broken_event_rules(events):
    return event_violations(events[1], events[0])


@pytest.mark.parametrize("rule", EVENT_RULES)
def test_c7_subscription_events_are_possible(broken_event_rules, rule):
    who = broken_event_rules[rule]
    assert len(who) == 0, f"{len(who):,} users, first {who[:3]}"


def _dates(events, kind):
    return events[events["event_type"] == kind].set_index("user_id")["event_date"]


def test_no_downgrade_after_an_upgrade_on_the_last_day(events):
    upgraded = _dates(events[1], "upgrade")
    last_day = set(upgraded.index[upgraded == LAST_DAY])
    assert len(last_day) >= 5
    assert last_day.isdisjoint(_dates(events[1], "downgrade").index)


def test_renewal_on_the_day_of_an_upgrade_comes_first(events):
    """Holds before v3 too: the renewal has the lower id and the tier before the upgrade."""
    e = events[1]
    both = e[e["event_type"] == "renew"].merge(
        e[e["event_type"] == "upgrade"], on=["user_id", "event_date"], suffixes=("", "_upgrade")
    )
    assert len(both) >= 3
    assert (both["event_id"] < both["event_id_upgrade"]).all()
    assert (both["to_tier"] == both["from_tier_upgrade"]).all()


def test_the_day_of_a_cancel_has_no_other_event(events):
    e, cancelled = events[1], _dates(events[1], "cancel")
    others = e[e["event_type"] != "cancel"]
    days_before = (others["user_id"].map(cancelled) - others["event_date"]).dt.days
    assert (days_before == 0).sum() == 0
    assert (days_before == 1).sum() > 0  # the day before is not removed


def test_only_impossible_events_are_removed(events):
    """Shares that follow from the probabilities, which do not change."""
    users, e = events
    leaving = users[users["persona"] == "about_to_churn"]
    has = {k: leaving["user_id"].isin(_dates(e, k).index)
           for k in ("upgrade", "downgrade", "cancel")}
    assert has["cancel"].mean() == pytest.approx(0.40, abs=0.025)
    # 35% draw a downgrade. It falls on or after a cancel (40%) with probability 14.5 / 42.
    can_downgrade = (leaving["subscription_tier"] != "free") & ~has["upgrade"]
    expected = 0.35 * (1 - 0.40 * 14.5 / 42)
    assert has["downgrade"][can_downgrade].mean() == pytest.approx(expected, abs=0.03)


# ---------------------------------------------------------------------------
# C8: payments
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def payments():
    """(users, payments), with many leaving users, because they skip and refund the most."""
    users = make_users(hardcore=500, regular=500, casual=500, about_to_churn=8_000)
    return users, generate_payments(users, seed=SEED)


def test_c8_half_of_the_leaving_users_skip_the_third_payment(payments):
    """About 4,000 paying users, so 45-55% is six standard errors wide on each side."""
    assert 0.45 <= third_payment_shares(payments[1], payments[0])["about_to_churn"] <= 0.55


def test_c8_everybody_else_has_the_third_payment(payments):
    """Holds before v3 too."""
    assert third_payment_shares(payments[1], payments[0])["others"] == 1.0


def test_c8_refund_dates(payments):
    assert refund_date_problems(payments[1]) == {}


def test_refunds_take_1_to_14_days_equally_often(payments):
    p = payments[1]
    assert refund_date_problems(p) == {}
    refunded = p[p["status"] == "refunded"]
    refund_date = pd.to_datetime(refunded["refund_date"])
    share = (refund_date - pd.to_datetime(refunded["payment_date"])).dt.days.value_counts(
        normalize=True
    )
    assert sorted(share.index) == list(range(1, 15))
    assert share.to_numpy() == pytest.approx(1 / 14, abs=5 * (1 / 14 / len(refunded)) ** 0.5)
    assert (refund_date > LAST_DAY).any()  # may be later than the end of the data


def test_refund_date_has_the_type_of_the_payment_date(payments):
    types = {f.name: f.type for f in pa.Schema.from_pandas(payments[1])}
    assert types.get("refund_date") == types["payment_date"]


# ---------------------------------------------------------------------------
# C9: what must not change, seed 42 against v2
# ---------------------------------------------------------------------------

def checksum(table: pd.DataFrame) -> str:
    """Of the values as text, row by row, so that it does not depend on file format or dtypes."""
    rows = zip(*(table[c].tolist() for c in table.columns))
    text = "\n".join(["|".join(table.columns), *("|".join(map(str, r)) for r in rows)])
    return hashlib.sha256(text.encode()).hexdigest()


def profiles_checksum(profiles: pd.DataFrame) -> str:
    """With decay_floor rounded to 12 digits. It is calculated as low + range * random, which some
    processors round once (Apple's) and others twice (x86-64 on GitHub). The last bit then differs
    for some users, by 5.6e-17 at most, although the random numbers are the same."""
    return checksum(profiles.assign(decay_floor=profiles["decay_floor"].round(12)).reset_index())


# Day of March and status of a third monthly payment, as one letter.
THIRD_CODES = {
    (day, status): chr(ord("a") + 3 * (day - 2) + i)
    for day in range(2, 7) for i, status in enumerate(("success", "failed", "refunded"))
}


def is_third_of_leaving(payments: pd.DataFrame, users: pd.DataFrame) -> pd.Series:
    leaving = users.loc[users["persona"] == "about_to_churn", "user_id"]
    return (
        (payments["payment_type"] == "subscription") & payments["user_id"].isin(leaving)
        & (pd.to_datetime(payments["payment_date"]).dt.month == 3)
    )


# Computed from the v2 files in data/raw on 2026-12-28, because v3 replaces those files. The hot weeks
# and decay profiles are not stored there: they are what the generator of v2 draws for seed 42, and
# the v2 sessions show them (peaks in weeks 8 and 9, no session of a full churner from week 9 on).
USERS_V2 = "a35c72e0718e4fe93c763f077a41e206093e3c7b8930cbd661747f7f61601773"
CATALOG_V2 = "8d22f0d43f1006bd6c51c7c3ecdfc8dc2ea5e5c18bdc583246336aada4690a91"
HOT_WEEKS_V2 = {8: 1.73, 9: 1.65}
PROFILES_V2 = "613d44e617e6bb94a8eeb1df64f3d570c290803d5b6f9f9f223966cbae25092e"
PAYMENTS_V2 = "5fd321aa751874611d896c2224f0003cdecfe361b48ca7df7c159b45318aba7d"
# One letter of THIRD_CODES per paying about_to_churn user, in the order of user_id.
THIRD_PAYMENTS_V2 = (
    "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"
)


@pytest.fixture(scope="module")
def users_42():
    return generate_users("small", seed=42)


@pytest.fixture(scope="module")
def payments_42(users_42):
    return generate_payments(users_42, seed=42)


def test_c9_users_are_the_ones_of_v2(users_42):
    assert checksum(users_42) == USERS_V2


def test_c9_game_catalog_is_the_one_of_v2():
    assert checksum(generate_game_catalog(seed=42)) == CATALOG_V2


def test_c9_hot_weeks_are_the_ones_of_v2():
    assert _generate_hot_weeks(np.random.default_rng(42)) == HOT_WEEKS_V2


def test_hot_weeks_still_come_first_in_the_session_stream(ordered):
    """The generated sessions have to show the hot weeks that the seed gives on its own."""
    hot = _generate_hot_weeks(np.random.default_rng(SEED))
    personas = session_population()[0].set_index("user_id")["persona"]
    starts = ordered.loc[ordered["user_id"].map(personas) == "hardcore", "start_time"]
    count = ((starts - DATA_START).dt.days // 7 + 1).value_counts().sort_index()
    ratio = count / count.drop(list(hot)).mean()
    assert {int(w) for w in ratio.index[ratio > 1.2]} == set(hot)
    for week, multiplier in hot.items():
        assert ratio[week] == pytest.approx(multiplier, rel=0.1)


def test_c9_decay_profiles_are_the_ones_of_v2(users_42):
    assert profiles_checksum(draw_decay_profiles(users_42, seed=42)) == PROFILES_V2


def test_c9_other_payments_are_the_ones_of_v2(payments_42, users_42):
    """All rows except the third monthly payments of leaving users."""
    columns = ["user_id", "payment_date", "amount_usd", "payment_type", "payment_method", "status"]
    rest = payments_42.loc[~is_third_of_leaving(payments_42, users_42), columns]
    assert checksum(rest.sort_values(columns)) == PAYMENTS_V2


def test_c9_third_payments_are_skipped_but_not_changed(payments_42, users_42):
    paying = users_42[(users_42["persona"] == "about_to_churn")
                      & (users_42["subscription_tier"] != "free")].set_index("user_id")
    codes = zlib.decompress(base64.b64decode(THIRD_PAYMENTS_V2)).decode()
    v2 = dict(zip(sorted(paying.index), codes, strict=True))

    third = payments_42[is_third_of_leaving(payments_42, users_42)]
    assert third["user_id"].is_unique
    found = {
        user: THIRD_CODES[day.day, status]
        for user, day, status in zip(third["user_id"], third["payment_date"], third["status"])
    }
    assert found == {user: v2[user] for user in found}
    price = third["user_id"].map(paying["subscription_tier"]).map(
        {"priority": 9.99, "ultimate": 19.99}
    )
    assert (third["amount_usd"] == price).all()
    method = payments_42.groupby("user_id")["payment_method"].nunique()
    assert (method == 1).all()  # every user pays with one method, and the checksum covers it
    assert 0.45 <= 1 - len(found) / len(v2) <= 0.55, "the third payment is not skipped by half"
