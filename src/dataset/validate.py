"""Validate generated data: weekly features (Phase 2) and train/val/test splits (Phase 3).

Ports the assertions of `notebooks/phase2_validation.ipynb` and
`notebooks/phase3_validation.ipynb` to plain pandas, so they run without Spark
after every data regeneration. Every check runs even if an earlier one fails.

Reads:
  - <raw-dir>/users.parquet
  - <raw-dir>/session_logs.parquet
  - <processed-dir>/weekly_features.parquet
  - <processed-dir>/xgboost_{train,val,test}.parquet
  - <processed-dir>/lstm_{train,val,test}.npz

Run (exit code 0 = all passed, 1 = at least one failed, 2 = files missing):
  uv run python -m src.dataset.validate [--raw-dir DIR] [--processed-dir DIR]
      [--obs-start-week N]

`--obs-start-week` must be the one the dataset was built with.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import PROCESSED_DIR, RAW_DIR
from src.windows import DEFAULT_WINDOWS, Windows

from .aggregation import LSTM_FEATURE_COLS, XGB_FEATURE_COLS
from .labels import prediction_days_without_sessions

SPLITS = ("train", "val", "test")
OBS_WEEKS = [1, 2, 3, 4]  # window-local week_num, see configs/temporal_conventions.md §2


@dataclass(frozen=True)
class Datasets:
    users: pd.DataFrame  # user_id, persona (persona is for validation only, never a feature)
    weekly: pd.DataFrame
    xgb: dict[str, pd.DataFrame]
    lstm: dict[str, dict[str, np.ndarray]]
    sessions: pd.DataFrame  # user_id, start_time: the raw data the labels come from
    windows: Windows = DEFAULT_WINDOWS


def load_datasets(
    raw_dir: str | Path = RAW_DIR,
    processed_dir: str | Path = PROCESSED_DIR,
    windows: Windows = DEFAULT_WINDOWS,
) -> Datasets:
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    lstm = {}
    for s in SPLITS:
        with np.load(processed_dir / f"lstm_{s}.npz", allow_pickle=True) as npz:
            lstm[s] = dict(npz)
    return Datasets(
        users=pd.read_parquet(raw_dir / "users.parquet", columns=["user_id", "persona"]),
        weekly=pd.read_parquet(processed_dir / "weekly_features.parquet"),
        xgb={s: pd.read_parquet(processed_dir / f"xgboost_{s}.parquet") for s in SPLITS},
        lstm=lstm,
        sessions=pd.read_parquet(
            raw_dir / "session_logs.parquet", columns=["user_id", "start_time"]
        ),
        windows=windows,
    )


# ---------------------------------------------------------------------------
# Check registry
# ---------------------------------------------------------------------------

class CheckFailed(Exception):
    """Raised by a check when the data breaks its rule."""


Check = Callable[[Datasets], str]  # returns a one-line summary, raises CheckFailed
CHECKS: dict[str, Check] = {}


def check(fn: Check) -> Check:
    """Register a check under its function name."""
    CHECKS[fn.__name__] = fn
    return fn


def _require(condition: bool, message: str) -> None:
    # Not `assert`: that disappears under `python -O`.
    if not condition:
        raise CheckFailed(message)


def _persona_means(d: Datasets, cols: list[str]) -> pd.DataFrame:
    return d.weekly.merge(d.users, on="user_id").groupby("persona")[cols].mean()


def _weekly_means(d: Datasets, persona: str, cols: list[str]) -> pd.DataFrame:
    """Mean of each column per week_num, for one persona."""
    ids = d.users.loc[d.users["persona"] == persona, "user_id"]
    return d.weekly[d.weekly["user_id"].isin(ids)].groupby("week_num")[cols].mean()


# ---------------------------------------------------------------------------
# Weekly features — structure
# ---------------------------------------------------------------------------

@check
def weekly_covers_all_users(d: Datasets) -> str:
    n_users, n_rows = len(d.users), len(d.weekly)
    _require(
        n_rows == n_users * len(OBS_WEEKS),
        f"expected {n_users * len(OBS_WEEKS):,} rows, got {n_rows:,}",
    )
    n_seen = d.weekly["user_id"].nunique()
    _require(n_seen == n_users, f"expected {n_users:,} unique users, got {n_seen:,}")
    return f"{n_rows:,} rows = {n_users:,} users x {len(OBS_WEEKS)} weeks"


@check
def weekly_has_no_duplicates(d: Datasets) -> str:
    n = int(d.weekly.duplicated(["user_id", "week_num"]).sum())
    _require(n == 0, f"{n:,} duplicate (user_id, week_num) rows")
    return "every (user_id, week_num) pair is unique"


@check
def weekly_weeks_are_uniform(d: Datasets) -> str:
    counts = d.weekly["week_num"].value_counts().sort_index()
    _require(counts.index.tolist() == OBS_WEEKS, f"week_num values: {counts.index.tolist()}")
    _require(counts.nunique() == 1, f"uneven rows per week: {counts.to_dict()}")
    return f"weeks 1-4 with {counts.iloc[0]:,} rows each"


NEVER_NULL_COLS = [
    "user_id", "week_num", "weekly_session_count",
    "avg_session_duration_min", "total_playtime_min",
    "weekly_session_count_norm", "total_playtime_min_norm",
    "peak_hour_ratio", "weekend_ratio", "session_regularity",
    "longest_inactive_days", "daily_playtime_std",
    "current_tier_numeric", "days_since_signup",
    "tier_changes_count", "has_downgraded",
    "total_spend_last_4w", "payment_count_last_4w",
    "failed_payment_count", "refund_count",
]


@check
def weekly_filled_columns_have_no_nulls(d: Datasets) -> str:
    nulls = d.weekly[NEVER_NULL_COLS].isna().sum()
    _require(nulls.sum() == 0, f"nulls in {nulls[nulls > 0].to_dict()}")
    return f"{len(NEVER_NULL_COLS)} columns without nulls"


@check
def weekly_wow_change_null_in_week_1(d: Datasets) -> str:
    cols = ["session_count_wow_change", "playtime_wow_change"]
    filled = d.weekly.loc[d.weekly["week_num"] == 1, cols].notna().sum()
    _require(filled.sum() == 0, f"week 1 has no prior week, but has values: {filled.to_dict()}")
    return "no week-1 row has a week-over-week change"


def _require_null_iff_no_sessions(d: Datasets, cols: list[str]) -> str:
    no_sessions = d.weekly["weekly_session_count"] == 0
    for col in cols:
        n = int((d.weekly[col].isna() != no_sessions).sum())
        _require(n == 0, f"{col}: {n:,} rows where null does not match a zero-session week")
    return f"{len(cols)} columns null in exactly the {no_sessions.sum():,} zero-session weeks"


@check
def weekly_streaming_nulls_match_inactive_weeks(d: Datasets) -> str:
    return _require_null_iff_no_sessions(d, [
        "avg_latency", "avg_fps", "frame_drop_rate", "disconnect_rate",
        "avg_bitrate", "avg_jitter", "packet_loss_avg", "crash_exit_ratio",
    ])


@check
def weekly_game_nulls_match_inactive_weeks(d: Datasets) -> str:
    return _require_null_iff_no_sessions(
        d, ["unique_games_played", "top_game_concentration", "genre_entropy"]
    )


@check
def weekly_inactive_days_match_inactive_weeks(d: Datasets) -> str:
    """No sessions means inactive, not unknown: the streak covers at least that whole week."""
    idle = d.weekly[d.weekly["weekly_session_count"] == 0]
    days = idle["longest_inactive_days"]
    n = int((~days.between(7, 7 * idle["week_num"])).sum())
    _require(n == 0, f"{n:,} zero-session weeks with a streak below 7 or above 7 x week_num")
    return f"streak of 7 days or more in all {len(idle):,} zero-session weeks"


# ---------------------------------------------------------------------------
# Weekly features — value ranges
# ---------------------------------------------------------------------------

RATIO_COLS = [
    "peak_hour_ratio", "weekend_ratio", "crash_exit_ratio",
    "packet_loss_avg", "top_game_concentration",
]

NON_NEGATIVE_COLS = [
    "weekly_session_count", "avg_session_duration_min", "total_playtime_min",
    "weekly_session_count_norm", "total_playtime_min_norm",
    "session_regularity", "longest_inactive_days",
    "avg_latency", "avg_fps", "avg_bitrate", "avg_jitter",
    "frame_drop_rate", "disconnect_rate",
    "unique_games_played", "genre_entropy",
    "daily_playtime_std", "daily_playtime_cv", "session_duration_std",
    "days_since_signup", "tier_changes_count",
    "total_spend_last_4w", "payment_count_last_4w",
    "failed_payment_count", "refund_count",
]


@check
def weekly_ratios_between_0_and_1(d: Datasets) -> str:
    low, high = d.weekly[RATIO_COLS].min(), d.weekly[RATIO_COLS].max()
    bad = [c for c in RATIO_COLS if low[c] < 0 or high[c] > 1]
    _require(not bad, f"outside [0, 1]: {bad}")
    return f"{len(RATIO_COLS)} ratio columns within [0, 1]"


@check
def weekly_values_non_negative(d: Datasets) -> str:
    low = d.weekly[NON_NEGATIVE_COLS].min()
    _require(not (low < 0).any(), f"negative minimum: {low[low < 0].to_dict()}")
    return f"{len(NON_NEGATIVE_COLS)} columns without negative values"


@check
def weekly_normalized_median_near_1(d: Datasets) -> str:
    """Median among active users is ~1 every week, i.e. hot-week effects are gone."""
    cols = ["weekly_session_count_norm", "total_playtime_min_norm"]
    active = d.weekly[d.weekly["weekly_session_count"] > 0]
    medians = active.groupby("week_num")[cols].median()
    _require(
        bool(medians.ge(0.9).all(axis=None) and medians.le(1.1).all(axis=None)),
        f"medians by week outside 0.9-1.1: {medians.round(2).to_dict('list')}",
    )
    return f"medians between {medians.min(axis=None):.2f} and {medians.max(axis=None):.2f}"


# ---------------------------------------------------------------------------
# Weekly features — persona behavior (see configs/data_design.md)
# ---------------------------------------------------------------------------

@check
def persona_session_ordering(d: Datasets) -> str:
    m = _persona_means(d, ["weekly_session_count", "total_playtime_min"])
    n, playtime = m["weekly_session_count"], m["total_playtime_min"]
    _require(
        n["hardcore"] > n["regular"] > n["casual"],
        f"sessions/week not hardcore > regular > casual: {n.round(2).to_dict()}",
    )
    _require(
        playtime["hardcore"] > playtime["regular"],
        f"playtime not hardcore > regular: {playtime.round(0).to_dict()}",
    )
    return "sessions/week: hardcore {hardcore:.1f} > regular {regular:.1f} > casual {casual:.1f}".format(**n)


@check
def persona_engagement_decay(d: Datasets) -> str:
    m = _persona_means(d, ["session_count_vs_baseline", "longest_inactive_days"])
    ratio, inactive = m["session_count_vs_baseline"], m["longest_inactive_days"]
    _require(
        ratio["about_to_churn"] < ratio["regular"],
        f"vs_baseline not about_to_churn < regular: {ratio.round(2).to_dict()}",
    )
    _require(
        inactive["about_to_churn"] > inactive["hardcore"],
        f"inactive days not about_to_churn > hardcore: {inactive.round(2).to_dict()}",
    )
    return (
        f"sessions vs baseline: about_to_churn {ratio['about_to_churn']:.2f} "
        f"< regular {ratio['regular']:.2f}"
    )


@check
def persona_game_diversity(d: Datasets) -> str:
    m = _persona_means(d, ["unique_games_played", "genre_entropy", "top_game_concentration"])
    hardcore, casual = m.loc["hardcore"], m.loc["casual"]
    for col in ("unique_games_played", "genre_entropy"):
        _require(
            hardcore[col] > casual[col],
            f"{col}: hardcore {hardcore[col]:.2f} should exceed casual {casual[col]:.2f}",
        )
    col = "top_game_concentration"
    _require(
        casual[col] > hardcore[col],
        f"{col}: casual {casual[col]:.2f} should exceed hardcore {hardcore[col]:.2f}",
    )
    return (
        f"games/week: hardcore {hardcore['unique_games_played']:.1f} "
        f"> casual {casual['unique_games_played']:.1f}"
    )


@check
def persona_subscription_and_payment(d: Datasets) -> str:
    m = _persona_means(d, ["current_tier_numeric", "total_spend_last_4w", "has_downgraded"])
    for col in ("current_tier_numeric", "total_spend_last_4w"):
        _require(
            m.loc["hardcore", col] > m.loc["casual", col],
            f"{col} not hardcore > casual: {m[col].round(2).to_dict()}",
        )
    downgraded = m["has_downgraded"]
    _require(
        downgraded["about_to_churn"] > downgraded["hardcore"],
        f"downgrade rate not about_to_churn > hardcore: {downgraded.round(3).to_dict()}",
    )
    return (
        f"downgrade rate: about_to_churn {downgraded['about_to_churn']:.1%} "
        f"> hardcore {downgraded['hardcore']:.1%}"
    )


@check
def churner_activity_declines(d: Datasets) -> str:
    """The core pattern the models must learn: about_to_churn users fade week 1 -> 4."""
    w = _weekly_means(
        d,
        "about_to_churn",
        ["weekly_session_count_norm", "playtime_vs_baseline", "longest_inactive_days"],
    )
    sessions = w["weekly_session_count_norm"]
    trend = " -> ".join(f"{v:.2f}" for v in sessions)
    _require(sessions[4] < sessions[1], f"week 4 sessions not below week 1: {trend}")
    _require(sessions[3] < sessions[2], f"week 3 sessions not below week 2: {trend}")
    baseline = w["playtime_vs_baseline"]
    _require(baseline[4] < 1.0, f"week 4 playtime vs baseline is {baseline[4]:.2f}, not < 1")
    inactive = w["longest_inactive_days"]
    _require(
        inactive[4] > inactive[1],
        f"inactive days did not grow: {inactive[1]:.2f} -> {inactive[4]:.2f}",
    )
    return f"about_to_churn normalized sessions by week: {trend}"


@check
def hardcore_activity_is_stable(d: Datasets) -> str:
    s = _weekly_means(d, "hardcore", ["weekly_session_count_norm"])["weekly_session_count_norm"]
    change = abs(s[1] - s[4]) / s[1]
    _require(change < 0.3, f"normalized sessions changed {change:.0%} from week 1 to 4")
    return f"hardcore normalized sessions changed {change:.1%} from week 1 to 4"


# ---------------------------------------------------------------------------
# Splits — structure
# ---------------------------------------------------------------------------

@check
def splits_have_all_rows(d: Datasets) -> str:
    n_users = len(d.users)
    n_xgb = sum(len(d.xgb[s]) for s in SPLITS)
    n_lstm = sum(len(d.lstm[s]["X"]) for s in SPLITS)
    _require(n_xgb == n_users, f"XGBoost rows: {n_xgb:,}, users: {n_users:,}")
    _require(n_lstm == n_users, f"LSTM rows: {n_lstm:,}, users: {n_users:,}")
    return f"{n_users:,} users in both formats"


@check
def splits_disjoint_and_exhaustive(d: Datasets) -> str:
    all_users = set(d.users["user_id"])
    ids_by_format = {
        "XGBoost": [set(d.xgb[s].index) for s in SPLITS],
        "LSTM": [set(d.lstm[s]["user_ids"]) for s in SPLITS],
    }
    for fmt, (train, val, test) in ids_by_format.items():
        overlap = (train & val) | (train & test) | (val & test)
        _require(not overlap, f"{fmt}: {len(overlap):,} users in more than one split")
        _require(train | val | test == all_users, f"{fmt}: splits do not match the users table")
    return "no user is missing or in two splits"


@check
def splits_same_users_in_both_formats(d: Datasets) -> str:
    for s in SPLITS:
        diff = set(d.xgb[s].index) ^ set(d.lstm[s]["user_ids"])
        _require(not diff, f"{s}: {len(diff):,} users in only one format")
    return "XGBoost and LSTM use the same user partition"


@check
def splits_same_schema(d: Datasets) -> str:
    """The columns are the ones listed in aggregation.py, so nothing else can slip in as a feature."""
    xgb_cols = [*XGB_FEATURE_COLS, "churn"]
    lstm_shape = (len(OBS_WEEKS), len(LSTM_FEATURE_COLS))
    for s in SPLITS:
        for fmt, found, expected in (
            ("XGBoost", list(d.xgb[s].columns), xgb_cols),
            ("LSTM", [str(c) for c in d.lstm[s]["feature_names"]], LSTM_FEATURE_COLS),
        ):
            difference = sorted(set(found) ^ set(expected)) or "their order"
            _require(found == expected, f"{s}: {fmt} columns differ in {difference}")
        shape = d.lstm[s]["X"].shape[1:]
        _require(shape == lstm_shape, f"{s}: LSTM shape {shape}, expected {lstm_shape}")
    return f"XGBoost {len(xgb_cols)} columns, LSTM {lstm_shape[0]} weeks x {lstm_shape[1]} features"


# ---------------------------------------------------------------------------
# Splits — labels
# ---------------------------------------------------------------------------

@check
def labels_stratified(d: Datasets) -> str:
    rates = {s: d.xgb[s]["churn"].mean() for s in SPLITS}
    text = ", ".join(f"{s} {r:.2%}" for s, r in rates.items())
    spread = max(rates.values()) - min(rates.values())
    # Splits hold whole users, so the rates of small splits differ by up to 3 users even when the
    # split is right. That only matters below 600 users per split (`--scale tiny`).
    limit = max(0.005, 3 / min(len(d.xgb[s]) for s in SPLITS))
    _require(spread < limit, f"churn rates differ by {limit * 100:.1f} pp or more: {text}")
    return f"churn rate: {text}"


@check
def labels_match_between_formats(d: Datasets) -> str:
    for s in SPLITS:
        xgb_y = d.xgb[s].loc[d.lstm[s]["user_ids"], "churn"].to_numpy()
        n = int((xgb_y != d.lstm[s]["y"]).sum())
        _require(n == 0, f"{s}: {n:,} labels differ")
    return "LSTM y equals the XGBoost churn column"


@check
def raw_sessions_cover_prediction_window(d: Datasets) -> str:
    missing = prediction_days_without_sessions(d.sessions, d.windows)
    _require(not missing, f"no sessions on {len(missing)} days: {', '.join(map(str, missing))}")
    return f"sessions on every day from {d.windows.obs_end} to before {d.windows.pred_end}"


@check
def labels_match_raw_sessions(d: Datasets) -> str:
    """Counted again from the raw sessions, not with the code that made the labels."""
    start = d.sessions["start_time"]
    in_window = (start >= pd.Timestamp(d.windows.obs_end)) & (
        start < pd.Timestamp(d.windows.pred_end)
    )
    played = d.sessions.loc[in_window, "user_id"].unique()
    for s in SPLITS:
        churn = d.xgb[s]["churn"]
        wrong = churn.index[churn.to_numpy() != ~churn.index.isin(played)]
        _require(len(wrong) == 0, f"{s}: {len(wrong):,} wrong labels, first {list(wrong[:3])}")
    return f"churn = no session in the prediction window, for all {len(d.users):,} users"


@check
def labels_match_persona_design(d: Datasets) -> str:
    churn = pd.concat([d.xgb[s]["churn"] for s in SPLITS]).rename_axis("user_id").reset_index()
    rate = churn.merge(d.users, on="user_id").groupby("persona")["churn"].mean()
    text = ", ".join(f"{p} {r:.1%}" for p, r in rate.items())
    _require(rate["about_to_churn"] > 0.5, f"about_to_churn should be above 50%: {text}")
    _require(rate["hardcore"] < 0.01, f"hardcore should be below 1%: {text}")
    _require(rate["regular"] < 0.05, f"regular should be below 5%: {text}")
    return f"churn rate: {text}"


# ---------------------------------------------------------------------------
# Splits — features
# ---------------------------------------------------------------------------

LEAKY_COLS = {"persona", "subscription_tier", "signup_date", "user_id"}


@check
def features_have_no_leakage(d: Datasets) -> str:
    xgb_features = set(d.xgb["train"].columns) - {"churn"}
    lstm_features = set(d.lstm["train"]["feature_names"])
    _require(not xgb_features & LEAKY_COLS, f"XGBoost: {xgb_features & LEAKY_COLS}")
    _require(not lstm_features & LEAKY_COLS, f"LSTM: {lstm_features & LEAKY_COLS}")
    return f"none of {sorted(LEAKY_COLS)} is a feature"


@check
def lstm_has_no_nan(d: Datasets) -> str:
    for s in SPLITS:
        n = int(np.isnan(d.lstm[s]["X"]).sum())
        _require(n == 0, f"{s}: {n:,} NaN values")
    return "no NaN in any LSTM tensor"


@check
def churners_have_fewer_last_week_sessions(d: Datasets) -> str:
    """The decay is learnable: churners have < 50% of the others' last-week sessions."""
    mean = d.xgb["train"].groupby("churn")["weekly_session_count_last"].mean()
    text = f"last-week sessions in train: churn {mean[1]:.2f}, no churn {mean[0]:.2f}"
    _require(mean[1] < mean[0] * 0.5, text)
    return text


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_checks(d: Datasets) -> dict[str, str]:
    """Run every check, print PASS/FAIL per check, return {name: reason} of failures."""
    failures = {}
    for name, fn in CHECKS.items():
        try:
            print(f"PASS  {name}: {fn(d)}")
        except Exception as exc:  # a missing column is a failed check, not a crash
            reason = str(exc) if isinstance(exc, CheckFailed) else f"{type(exc).__name__}: {exc}"
            failures[name] = reason
            print(f"FAIL  {name}: {reason}")
    print(f"\n{len(CHECKS)} checks: {len(CHECKS) - len(failures)} passed, {len(failures)} failed")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate weekly features and dataset splits.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="default: %(default)s")
    parser.add_argument(
        "--processed-dir", type=Path, default=PROCESSED_DIR, help="default: %(default)s"
    )
    parser.add_argument(
        "--obs-start-week",
        type=int,
        default=DEFAULT_WINDOWS.obs_start_week,
        help="first week of the 4-week observation window (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    try:
        datasets = load_datasets(
            args.raw_dir, args.processed_dir, Windows(obs_start_week=args.obs_start_week)
        )
    except FileNotFoundError as exc:
        print(f"Cannot validate, file missing: {exc}", file=sys.stderr)
        return 2
    return 1 if run_checks(datasets) else 0


if __name__ == "__main__":
    sys.exit(main())
