import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# --- Temporal config ---
OBS_START = pd.Timestamp("2024-01-01")
OBS_WEEKS = 12

# --- Persona behavior profiles ---
PERSONA_PROFILES = {
    "hardcore": {
        "sessions_per_week": (14, 3),
        "weekly_count_sigma": 1,
        "session_duration_min": (150, 40),
        "peak_hour_ratio": 0.5,
        "weekend_ratio": 0.4,
    },
    "regular": {
        "sessions_per_week": (6, 2),
        "weekly_count_sigma": 1,
        "session_duration_min": (90, 30),
        "peak_hour_ratio": 0.6,
        "weekend_ratio": 0.5,
    },
    "casual": {
        "sessions_per_week": (2, 2),  # v2: sigma 1 -> 2, see "v2 hardening" below
        "weekly_count_sigma": 2,  # v2: 1 -> 2
        "session_duration_min": (40, 15),
        "peak_hour_ratio": 0.7,
        "weekend_ratio": 0.6,
    },
    "about_to_churn": {
        "sessions_per_week": (5, 2),
        "weekly_count_sigma": 1,
        "session_duration_min": (80, 25),
        "peak_hour_ratio": 0.6,
        "weekend_ratio": 0.5,
    },
}

# --- Streaming quality by subscription tier ---
QUALITY_PROFILES = {
    "free":     {"latency": (50, 20), "fps": (45, 10), "bitrate": (10, 3),  "jitter": (30, 15), "packet_loss": (0.05, 0.03)},
    "priority": {"latency": (30, 10), "fps": (55, 8),  "bitrate": (25, 5),  "jitter": (15, 8),  "packet_loss": (0.02, 0.01)},
    "ultimate": {"latency": (18, 5),  "fps": (58, 5),  "bitrate": (40, 8),  "jitter": (8, 4),   "packet_loss": (0.008, 0.005)},
}

RESOLUTIONS = ["720p", "1080p", "1440p", "4K"]
RESOLUTION_BY_TIER = {
    "free":     [0.50, 0.40, 0.08, 0.02],
    "priority": [0.10, 0.45, 0.35, 0.10],
    "ultimate": [0.02, 0.15, 0.40, 0.43],
}

EXIT_TYPES = ["normal", "crash", "disconnect", "timeout"]
EXIT_WEIGHTS_NORMAL = [0.85, 0.05, 0.07, 0.03]
EXIT_WEIGHTS_DEGRADED = [0.70, 0.12, 0.13, 0.05]  # v2: softened from [0.50, 0.18, 0.22, 0.10]

# --- v2 hardening (IMPLEMENTATION_PLAN.md M4) ---
# v1 was too easy (XGBoost test ROC-AUC 0.969): every about_to_churn user decayed on
# the same schedule. v2 makes the churn signal weaker and less uniform:
#   1. Decay onset differs per user, so late-onset users show only 1-2 decayed weeks
#      inside the observation window (calendar weeks 5-8).
#   2. Partial churners decay to a small nonzero floor instead of 0.0. They look like
#      churners but keep sparse sessions in weeks 9-10, so most are labeled churn=0.
#   3. Casual users vary more in session frequency, both between users and from week to
#      week (sigma 1 -> 2 for each, PERSONA_PROFILES), so more have quiet fortnights.
#   4. Exit types shift less while a user decays (EXIT_WEIGHTS_DEGRADED).
#   5. Bug fix: the weekly count noise no longer creates sessions in a week that has
#      decayed to exactly zero. In v1, ~25% of churners escaped the label that way.
# See configs/temporal_conventions.md section 3 for the resulting decay table.
DECAY_ONSET_WEEKS = (6, 7, 8)  # 1-indexed calendar weeks, equally likely (v1: always 6)
DECAY_PER_WEEK = 0.25
DECAY_END_WEEK = 9  # start of the prediction window: decay is complete from here on
PARTIAL_CHURNER_SHARE = 0.30  # share of about_to_churn users
PARTIAL_CHURNER_FLOOR = (0.15, 0.30)  # uniform range of the final decay factor

# Decay profiles use their own random stream. Drawing them from the session stream would
# move the hot event weeks, which are its first draw, and with them the churn rate.
_DECAY_PROFILE_STREAM = 1


# A session takes about 1.4 KB as a dict and a fraction of that in a DataFrame, so the dicts are
# converted every so many users. All at once, 200K users (14M sessions) would need over 20 GB.
USERS_PER_CHUNK = 5_000


# --- v3: sessions in the order of time (tasks/next-data-version/spec.md) ---
# Up to v2, the skip after a bad experience acted on the next session *generated*, whose day and
# hour were drawn afterwards, and 17% of the sessions started while the one before was running.
SKIP_AFTER_BAD_EXPERIENCE = 0.35
LATE_NIGHT_SHARE = 0.01  # start at 0:00-4:59 of the same day instead
MIN_MINUTES_BETWEEN_STARTS = 5
_MINUTES_PER_DAY = 24 * 60
_MINUTES_PER_WEEK = 7 * _MINUTES_PER_DAY


# --- Helper functions ---

def _apply_quality_impact(
    duration_min: float,
    avg_latency: float,
    disconnect_count: int,
    rng: np.random.Generator,
) -> tuple[float, str | None]:
    """
    Let poor quality dynamically cut session short and force exit type.
    Returns adjusted (duration_min, forced_exit_type or None).
    """
    forced_exit = None

    # High latency frustration: >100ms, chance to quit early
    if avg_latency > 100:
        quit_prob = min(0.6, (avg_latency - 100) / 200)
        if rng.random() < quit_prob:
            duration_min *= rng.uniform(0.2, 0.7)
            forced_exit = "disconnect"

    # Disconnect during session: each disconnect has chance to end session
    for _ in range(disconnect_count):
        if rng.random() < 0.3:
            duration_min *= rng.uniform(0.3, 0.8)
            forced_exit = "disconnect"
            break

    return max(5, duration_min), forced_exit


def _inject_noise(session: dict, rng: np.random.Generator) -> None:
    """
    Add realistic noise and outliers to one session, in place.
    """
    # 2% chance: AFK / forgot to close → extremely long session (3-12 hours)
    if rng.random() < 0.02:
        afk_duration = rng.uniform(180, 720)
        session["end_time"] = session["start_time"] + pd.Timedelta(minutes=afk_duration)
        session["avg_fps"] = round(rng.uniform(1, 10), 1)
        session["exit_type"] = "timeout"

    # 3% chance: latency spike
    if rng.random() < 0.03:
        session["avg_latency_ms"] = round(rng.uniform(150, 400), 1)
        session["avg_jitter_ms"] = round(rng.uniform(50, 150), 1)
        session["packet_loss_rate"] = round(rng.uniform(0.05, 0.2), 4)


def _draw_start(profile: dict, rng: np.random.Generator) -> int:
    """
    Draw the start of one session, in minutes from the start of its week.
    """
    is_weekend = rng.random() < profile["weekend_ratio"]
    if is_weekend:
        day_offset = rng.choice([5, 6])
    else:
        day_offset = rng.choice([0, 1, 2, 3, 4])

    is_peak = rng.random() < profile["peak_hour_ratio"]
    if is_peak:
        hour = rng.integers(19, 24)
    else:
        hour = rng.integers(8, 19)

    minute = rng.integers(0, 60)

    # Noise: late night session (0:00 - 5:00) on the same day
    if rng.random() < LATE_NIGHT_SHARE:
        hour = rng.integers(0, 5)
        minute = rng.integers(0, 60)

    return int(day_offset) * _MINUTES_PER_DAY + int(hour) * 60 + int(minute)


def _draw_week_starts(
    n: int, last_start: int | None, profile: dict, rng: np.random.Generator
) -> list[int]:
    """
    Draw `n` starts of one week, sorted, in minutes from the start of the week. A start less than
    MIN_MINUTES_BETWEEN_STARTS from another one, or from `last_start` (the last one of the week
    before, so negative), is drawn again.
    """
    taken = [] if last_start is None else [last_start]
    starts = []
    while len(starts) < n:
        start = _draw_start(profile, rng)
        if all(abs(start - other) >= MIN_MINUTES_BETWEEN_STARTS for other in taken):
            starts.append(start)
            taken.append(start)
    return sorted(starts)


def _end_at_next_start(sessions: list[dict]) -> None:
    """
    End every session that would still run when the next one starts, in place. `sessions` are all
    of one user, in the order of time. The frame drops shrink with the duration; every other
    column stays as drawn.
    """
    for session, following in zip(sessions, sessions[1:]):
        next_start = following["start_time"]
        if session["end_time"] > next_start:
            planned = (session["end_time"] - session["start_time"]).value
            shorter = (next_start - session["start_time"]).value
            session["total_frame_drops"] = session["total_frame_drops"] * shorter // planned
            session["end_time"] = next_start


def _generate_hot_weeks(rng: np.random.Generator) -> dict[int, float]:
    """
    Randomly select 2-3 weeks as 'hot event' weeks (new game launch, major update).
    Returns {calendar_week (1-indexed): activity_multiplier}.
    See configs/temporal_conventions.md for the week-numbering convention.
    """
    num_events = rng.integers(2, 4)
    hot_weeks = rng.choice(range(1, OBS_WEEKS + 1), size=num_events, replace=False)
    return {int(w): round(rng.uniform(1.3, 1.8), 2) for w in hot_weeks}


def draw_decay_profiles(users_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Draw each about_to_churn user's decay onset and final decay factor.
    Returns a DataFrame indexed by user_id with:
      onset_week  - first decayed calendar week (1-indexed)
      decay_floor - decay factor from DECAY_END_WEEK on; 0.0 except for partial churners
    Deterministic given (users_df, seed), so analyses can rebuild it. Like `persona`, it
    describes how the data was made and must never become a model feature.
    """
    rng = np.random.default_rng([seed, _DECAY_PROFILE_STREAM])
    n = len(users_df)
    onset_week = rng.choice(DECAY_ONSET_WEEKS, size=n)
    is_partial = rng.random(n) < PARTIAL_CHURNER_SHARE
    floor = rng.uniform(*PARTIAL_CHURNER_FLOOR, size=n)

    profiles = pd.DataFrame(
        {"onset_week": onset_week, "decay_floor": np.where(is_partial, floor, 0.0)},
        index=pd.Index(users_df["user_id"], name="user_id"),
    )
    return profiles[(users_df["persona"] == "about_to_churn").to_numpy()]


def _decay_multipliers(
    calendar_week: int, onset_week: int, decay_floor: float
) -> tuple[float, float]:
    """
    Return (decay_factor, duration_multiplier) for one 1-indexed calendar week.
    The factor drops by DECAY_PER_WEEK each week from onset, then jumps to its final level
    at DECAY_END_WEEK. Without the jump, users with onset 7-8 would still be active in the
    prediction window and would not churn.
    """
    if calendar_week < onset_week:
        return 1.0, 1.0
    if calendar_week >= DECAY_END_WEEK:
        decay_factor = decay_floor
    else:
        decay_factor = max(
            decay_floor, 1.0 - DECAY_PER_WEEK * (calendar_week - onset_week + 1)
        )
    duration_multiplier = max(0.3, 0.7 - 0.15 * (calendar_week - onset_week))
    return decay_factor, duration_multiplier


# --- Core generation ---

def _generate_user_sessions(
    user_id: str,
    persona: str,
    tier: str,
    game_ids: list[str],
    game_popularity_weights: np.ndarray,
    hot_weeks: dict[int, float],
    rng: np.random.Generator,
    onset_week: int | None = None,
    decay_floor: float = 0.0,
) -> list[dict]:
    """
    Generate one user's sessions in the order of time. `onset_week` is None for users who never
    decay (every persona except about_to_churn).
    """
    profile = PERSONA_PROFILES[persona]
    quality = QUALITY_PROFILES[tier]
    sessions = []

    base_sessions_per_week = max(1, rng.normal(*profile["sessions_per_week"]))
    had_bad_experience = False
    last_start = None  # of the week before, kept or skipped, in minutes from this week's start

    for week in range(OBS_WEEKS):
        # `week` is 0-indexed (0..OBS_WEEKS-1).
        # `calendar_week` is 1-indexed (1..12), matches the timeline used in
        # docs, notebooks, and feature engineering. ALWAYS branch on
        # calendar_week to avoid off-by-one bugs.
        # See configs/temporal_conventions.md for the canonical timeline.
        calendar_week = week + 1
        week_start = OBS_START + pd.Timedelta(weeks=week)

        # --- Decay logic for about_to_churn users (see _decay_multipliers) ---
        use_degraded_exit = onset_week is not None and calendar_week >= onset_week
        if use_degraded_exit:
            decay_factor, duration_multiplier = _decay_multipliers(
                calendar_week, onset_week, decay_floor
            )
        else:
            decay_factor, duration_multiplier = 1.0, 1.0

        # Number of sessions this week
        weekly_count = int(round(base_sessions_per_week * decay_factor))

        # Hot event week: boost activity (keyed by 1-indexed calendar_week)
        if calendar_week in hot_weeks:
            weekly_count = int(round(weekly_count * hot_weeks[calendar_week]))

        # Count noise. Skipped for a fully decayed week: noise around zero would create
        # sessions for a user who has already left (the M1 churn-gap bug).
        if weekly_count > 0:
            weekly_count = max(0, int(rng.normal(weekly_count, profile["weekly_count_sigma"])))

        # --- Timestamps ---
        # All of the week at once and sorted, so that "the next session" below is the next in time.
        starts = _draw_week_starts(weekly_count, last_start, profile, rng)
        if starts:
            last_start = starts[-1] - _MINUTES_PER_WEEK
        else:
            last_start = None  # a week without starts is far more than the minimum distance

        for start_minute in starts:
            # --- Bad experience carry-over: chance to skip this session ---
            if had_bad_experience:
                had_bad_experience = False
                if rng.random() < SKIP_AFTER_BAD_EXPERIENCE:
                    continue

            start_time = week_start + pd.Timedelta(minutes=start_minute)

            # --- Duration ---
            base_dur = max(10, rng.normal(*profile["session_duration_min"]))
            duration_min = max(10, base_dur * duration_multiplier)

            # Free tier: cap at 60 min
            if tier == "free":
                duration_min = min(duration_min, 60)

            # --- Game selection (weighted by popularity) ---
            game_id = rng.choice(game_ids, p=game_popularity_weights)

            # --- Streaming quality ---
            avg_latency = max(5, rng.normal(*quality["latency"]))
            avg_fps = np.clip(rng.normal(*quality["fps"]), 15, 120)
            avg_bitrate = max(3, rng.normal(*quality["bitrate"]))
            avg_jitter = max(0.5, rng.normal(*quality["jitter"]))
            packet_loss = np.clip(rng.normal(*quality["packet_loss"]), 0, 0.3)

            total_frames = int(avg_fps * duration_min * 60)
            frame_drop_rate = (
                rng.uniform(0.001, 0.02) if not use_degraded_exit
                else rng.uniform(0.01, 0.08)
            )
            total_frame_drops = int(total_frames * frame_drop_rate)

            disconnect_count = int(rng.poisson(0.3 if not use_degraded_exit else 1.5))
            input_lag = max(5, avg_latency * rng.uniform(0.8, 1.5))

            # --- Resolution ---
            resolution = rng.choice(RESOLUTIONS, p=RESOLUTION_BY_TIER[tier])

            # --- Quality impacts duration and exit ---
            duration_min, forced_exit = _apply_quality_impact(
                duration_min, avg_latency, disconnect_count, rng
            )
            end_time = start_time + pd.Timedelta(minutes=duration_min)

            # --- Exit type ---
            if forced_exit:
                exit_type = forced_exit
            else:
                exit_weights = EXIT_WEIGHTS_DEGRADED if use_degraded_exit else EXIT_WEIGHTS_NORMAL
                exit_type = rng.choice(EXIT_TYPES, p=exit_weights)

            session = {
                "user_id": user_id,
                "game_id": game_id,
                "start_time": start_time,
                "end_time": end_time,
                "stream_resolution": resolution,
                "avg_latency_ms": round(avg_latency, 1),
                "avg_fps": round(avg_fps, 1),
                "total_frame_drops": total_frame_drops,
                "disconnect_count": disconnect_count,
                "input_lag_ms": round(input_lag, 1),
                "avg_bitrate_mbps": round(avg_bitrate, 1),
                "avg_jitter_ms": round(avg_jitter, 1),
                "packet_loss_rate": round(packet_loss, 4),
                "exit_type": exit_type,
            }

            # --- Track bad experience for next session (noise does not count as one) ---
            had_bad_experience = exit_type in ("crash", "disconnect") or avg_latency > 120

            _inject_noise(session, rng)
            sessions.append(session)

    _end_at_next_start(sessions)

    return sessions


def generate_session_logs(
    users_df: pd.DataFrame,
    game_catalog_df: pd.DataFrame,
    seed: int = 42,
    users_per_chunk: int = USERS_PER_CHUNK,
) -> pd.DataFrame:
    """
    Generate all sessions, sorted by start time. `users_per_chunk` only limits memory; the
    result does not depend on it, because all users share one random stream in user order.
    """
    rng = np.random.default_rng(seed)

    # Prepare game selection weights based on popularity tier
    popularity_multiplier = {"S": 10, "A": 5, "B": 2, "C": 1}
    game_ids = game_catalog_df["game_id"].tolist()
    raw_weights = game_catalog_df["popularity_tier"].map(popularity_multiplier).values.astype(float)
    game_popularity_weights = raw_weights / raw_weights.sum()

    # Generate hot weeks (shared across all users — global event)
    hot_weeks = _generate_hot_weeks(rng)
    print(f"Hot event weeks: {hot_weeks}")

    decay_profiles = draw_decay_profiles(users_df, seed).to_dict("index")

    chunks = []
    rows = []  # sessions of the current chunk
    total_users = len(users_df)

    for n_done, (idx, row) in enumerate(users_df.iterrows(), start=1):
        if idx % 5000 == 0:
            print(f"  Generating sessions for user {idx + 1}/{total_users}...")

        user_sessions = _generate_user_sessions(
            user_id=row["user_id"],
            persona=row["persona"],
            tier=row["subscription_tier"],
            game_ids=game_ids,
            game_popularity_weights=game_popularity_weights,
            hot_weeks=hot_weeks,
            rng=rng,
            **decay_profiles.get(row["user_id"], {}),
        )
        rows.extend(user_sessions)
        if rows and (n_done % users_per_chunk == 0 or n_done == total_users):
            chunks.append(pd.DataFrame(rows))
            rows = []

    df = pd.concat(chunks, ignore_index=True)
    del chunks  # the sort below makes another full copy

    # Add session_id
    df.insert(0, "session_id", [f"S{i:08d}" for i in range(1, len(df) + 1)])

    # Sort by time
    df = df.sort_values("start_time").reset_index(drop=True)

    return df


if __name__ == "__main__":
    import os

    output_dir = os.path.join("data", "raw")

    # Load dependencies
    users_df = pd.read_parquet(os.path.join(output_dir, "users.parquet"))
    game_catalog_df = pd.read_parquet(os.path.join(output_dir, "game_catalog.parquet"))

    print(f"Loaded {len(users_df)} users, {len(game_catalog_df)} games")
    print("Generating session logs...")

    df = generate_session_logs(users_df, game_catalog_df)

    table = pa.Table.from_pandas(df, preserve_index=False)
    for col_name in ["start_time", "end_time"]:
        idx = table.schema.get_field_index(col_name)
        table = table.set_column(idx, col_name, table.column(idx).cast(pa.timestamp("us")))

    output_path = os.path.join(output_dir, "session_logs.parquet")
    pq.write_table(table, output_path)

    print(f"\nGenerated {len(df):,} sessions → {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")
    print(f"\nDate range: {df['start_time'].min()} ~ {df['start_time'].max()}")
    print("\nSessions per persona:")
    merged = df.merge(users_df[["user_id", "persona"]], on="user_id")
    print(merged.groupby("persona").size())
    print("\nExit type distribution:")
    print(df["exit_type"].value_counts(normalize=True).round(3))
    print("\nSample rows:")
    print(df.head(5).to_string(index=False))