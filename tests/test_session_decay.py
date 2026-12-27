"""Decay mechanics of the v2 session generator (configs/temporal_conventions.md section 3)."""

import numpy as np
import pandas as pd
import pytest

from src.data_generation.generate_game_catalog import generate_game_catalog
from src.data_generation.generate_session_logs import (
    DECAY_ONSET_WEEKS,
    OBS_START,
    PARTIAL_CHURNER_FLOOR,
    PARTIAL_CHURNER_SHARE,
    _decay_multipliers,
    _generate_hot_weeks,
    draw_decay_profiles,
    generate_session_logs,
)
from src.dataset.labels import compute_churn_labels


def _users(n: int, persona: str = "about_to_churn") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [f"U{i:06d}" for i in range(n)],
            "persona": persona,
            "subscription_tier": "priority",
        }
    )


@pytest.mark.parametrize(
    ("onset_week", "expected"),
    [
        # calendar weeks 5, 6, 7, 8, 9, 10
        (6, [1.0, 0.75, 0.50, 0.25, 0.0, 0.0]),  # the v1 schedule
        (7, [1.0, 1.0, 0.75, 0.50, 0.0, 0.0]),
        (8, [1.0, 1.0, 1.0, 0.75, 0.0, 0.0]),
    ],
)
def test_full_churners_reach_zero_at_week_9_for_every_onset(onset_week, expected):
    factors = [_decay_multipliers(week, onset_week, 0.0)[0] for week in range(5, 11)]
    assert factors == pytest.approx(expected)


def test_partial_churners_stop_at_their_floor():
    factors = [_decay_multipliers(week, 6, 0.30)[0] for week in range(5, 13)]
    assert factors == pytest.approx([1.0, 0.75, 0.50, 0.30, 0.30, 0.30, 0.30, 0.30])


def test_duration_multiplier_follows_the_onset():
    durations = [_decay_multipliers(week, 7, 0.0)[1] for week in range(6, 12)]
    assert durations == pytest.approx([1.0, 0.70, 0.55, 0.40, 0.30, 0.30])


def test_decay_profiles_cover_only_about_to_churn_users():
    users = _users(4)
    users["persona"] = ["regular", "about_to_churn", "casual", "about_to_churn"]
    assert draw_decay_profiles(users, seed=42).index.tolist() == ["U000001", "U000003"]


def test_decay_profiles_match_the_design_shares():
    profiles = draw_decay_profiles(_users(20_000), seed=42)
    onset_share = profiles["onset_week"].value_counts(normalize=True)
    assert set(onset_share.index) == set(DECAY_ONSET_WEEKS)
    assert onset_share.to_numpy() == pytest.approx(1 / 3, abs=0.02)

    partial = profiles.loc[profiles["decay_floor"] > 0, "decay_floor"]
    assert len(partial) / len(profiles) == pytest.approx(PARTIAL_CHURNER_SHARE, abs=0.02)
    assert partial.between(*PARTIAL_CHURNER_FLOOR).all()


def test_decay_profiles_are_deterministic():
    users = _users(100)
    pd.testing.assert_frame_equal(draw_decay_profiles(users, 1), draw_decay_profiles(users, 1))
    assert not draw_decay_profiles(users, 1).equals(draw_decay_profiles(users, 2))


def test_hot_weeks_for_seed_42_are_unchanged():
    """Hot weeks are the session stream's first draw; an earlier draw would move them."""
    assert _generate_hot_weeks(np.random.default_rng(42)) == {8: 1.73, 9: 1.65}


def test_full_churners_have_no_ghost_sessions():
    """The M1 bug: count noise gave ~25% of fully decayed users sessions in weeks 9-10."""
    users = _users(200)
    sessions = generate_session_logs(users, generate_game_catalog(seed=42), seed=42)
    floor = draw_decay_profiles(users, seed=42)["decay_floor"]
    full_churners = floor.index[floor == 0]

    week = (sessions["start_time"] - OBS_START).dt.days // 7 + 1
    late_users = set(sessions.loc[week >= 9, "user_id"])
    assert late_users.isdisjoint(full_churners)
    assert late_users  # partial churners do keep some sessions

    labels = compute_churn_labels(users, sessions).set_index("user_id")["churn"]
    assert (labels[full_churners] == 1).all()


def _mixed_users(n: int) -> pd.DataFrame:
    users = _users(n)
    users["persona"] = np.resize(["hardcore", "regular", "casual", "about_to_churn"], n)
    users["subscription_tier"] = np.resize(["free", "priority", "ultimate"], n)
    return users


@pytest.mark.parametrize("users_per_chunk", [1, 7, 40])
def test_chunk_size_does_not_change_the_sessions(users_per_chunk):
    """Chunks only limit memory: values, order, ids and dtypes have to stay the same."""
    users, games = _mixed_users(40), generate_game_catalog(seed=42)
    whole = generate_session_logs(users, games, seed=42, users_per_chunk=1_000)
    chunked = generate_session_logs(users, games, seed=42, users_per_chunk=users_per_chunk)
    pd.testing.assert_frame_equal(chunked, whole)


def test_first_session_ids_follow_the_user_order():
    """Ids are numbered before sorting by time, across chunks without gaps or repeats."""
    users = _mixed_users(20)
    sessions = generate_session_logs(
        users, generate_game_catalog(seed=42), seed=42, users_per_chunk=3
    )
    by_id = sessions.sort_values("session_id")
    assert by_id["session_id"].tolist() == [f"S{i:08d}" for i in range(1, len(sessions) + 1)]
    assert by_id["user_id"].is_monotonic_increasing
    assert sessions["start_time"].is_monotonic_increasing
