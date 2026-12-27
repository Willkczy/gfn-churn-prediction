"""What does the drift report find in this project's data, and can it be trusted? (M11, step 2)

Three questions, answered in docs/phase7_drift.md:

  sources      Why do weeks 11-12 look different? The same comparison, each time without one
               possible reason: other window length, users who leave, hot event weeks.
  unchanged    Does it stay silent when nothing changed? Two random halves of the same users in
               the same weeks, several times.
  changed      Does it notice a real change? The same halves, one of them altered on purpose.

`persona` is read only to take the leaving users out. No real monitoring could do that, and it
must never become a feature.

Run (the folder needs the windows named in WINDOWS, built with the feature pipeline):
  uv run python -m src.monitoring.drift_study --windows-dir DIR [--raw-dir DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.paths import MODELS_DIR, PROCESSED_DIR, RAW_DIR

from .drift_report import compare, flat_features

# Folder under --windows-dir -> options of the feature pipeline.
WINDOWS = {
    "obs6x2": "--obs-start-week 6 --obs-weeks 2",
    "obs7x2": "--obs-start-week 7 --obs-weeks 2",
    "obs11x2": "--obs-start-week 11 --obs-weeks 2",
}
LEAVING = "about_to_churn"
SEED = 20261227
N_HALVES = 10
QUALITY_COLS = [
    "avg_latency", "avg_fps", "frame_drop_rate", "disconnect_rate",
    "avg_bitrate", "avg_jitter", "packet_loss_avg", "crash_exit_ratio", "crash_exit_ratio_last",
]
LATENCY_FACTORS = (1.01, 1.02, 1.05, 1.10, 1.30)
LOST_SHARES = (0.05, 0.10, 0.20)
_JOBS = 2


def halves(features: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the users at random. Nothing differs between the two halves except chance."""
    first = np.random.default_rng(seed).permutation(len(features)) < len(features) // 2
    return features[first], features[~first]


def raise_latency(features: pd.DataFrame, factor: float) -> pd.DataFrame:
    """The network got slower. A mean of sessions scales like the sessions themselves."""
    return features.assign(avg_latency=features["avg_latency"] * factor)


def lose_quality_data(features: pd.DataFrame, share: float, seed: int = SEED) -> pd.DataFrame:
    """The streaming measurements of some users no longer arrive."""
    lost = np.random.default_rng(seed).random(len(features)) < share
    changed = features.copy()
    changed.loc[lost, QUALITY_COLS] = np.nan
    return changed


def _summary(table: pd.DataFrame) -> dict:
    columns = ["column", "score", "reference_mean", "current_mean"]
    return {
        "n_columns": len(table),
        "n_drifted": int(table["drifted"].sum()),
        "max_score": float(table["score"].max()),
        "drifted": table.loc[table["drifted"], columns].to_dict("records"),
    }


def comparisons(
    week_5_8: pd.DataFrame, windows: dict[str, pd.DataFrame], leaving: pd.Index
) -> dict[str, dict[str, tuple[pd.DataFrame, pd.DataFrame]]]:
    def stay(features):
        return features[~features.index.isin(leaving)]

    def playing(features):
        return features[features["weekly_session_count"] > 0]

    buffer = windows["obs11x2"]
    result = {
        "sources": {
            "weeks 5-8 / 11-12, all users": (week_5_8, buffer),
            "weeks 7-8 / 11-12, all users": (windows["obs7x2"], buffer),
            "weeks 7-8 / 11-12, users with a session": (
                playing(windows["obs7x2"]), playing(buffer),
            ),
            "weeks 7-8 / 11-12, without about_to_churn": (stay(windows["obs7x2"]), stay(buffer)),
            "weeks 6-7 / 11-12, without about_to_churn": (stay(windows["obs6x2"]), stay(buffer)),
        },
        "unchanged": {f"halves {i}": halves(buffer, SEED + i) for i in range(N_HALVES)},
    }
    first, second = halves(buffer, SEED)
    result["changed"] = {
        **{f"latency x {f:.2f}": (first, raise_latency(second, f)) for f in LATENCY_FACTORS},
        **{
            f"streaming data lost for {s:.0%} of the users": (first, lose_quality_data(second, s))
            for s in LOST_SHARES
        },
    }
    if "obs11x2_modified" in windows:  # altered in the raw sessions, not in the features
        result["changed"]["raw data, weeks 7-8 / 11-12 with latency x 1.30"] = (
            windows["obs7x2"], windows["obs11x2_modified"],
        )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Where the drift in weeks 11-12 comes from.")
    parser.add_argument("--windows-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "drift" / "study.json")
    args = parser.parse_args(argv)

    def load(folder: Path) -> pd.DataFrame:
        return flat_features(pd.read_parquet(folder / "weekly_features.parquet"))

    names = [*WINDOWS, "obs11x2_modified"]
    folders = {n: args.windows_dir / n for n in names if (args.windows_dir / n).is_dir()}
    frames = Parallel(_JOBS)(delayed(load)(f) for f in [args.processed_dir, *folders.values()])
    users = pd.read_parquet(args.raw_dir / "users.parquet", columns=["user_id", "persona"])
    leaving = pd.Index(users.loc[users["persona"] == LEAVING, "user_id"])

    todo = [
        (group, name, pair)
        for group, pairs in comparisons(
            frames[0], dict(zip(folders, frames[1:], strict=True)), leaving
        ).items()
        for name, pair in pairs.items()
    ]
    tables = Parallel(_JOBS)(delayed(compare)(*pair) for _, _, pair in todo)
    result: dict = {}
    for (group, name, _), table in zip(todo, tables, strict=True):
        result.setdefault(group, {})[name] = _summary(table)
        s = result[group][name]
        columns = ", ".join(d["column"] for d in s["drifted"][:6])
        print(f"{group:<10}{name:<52}{s['n_drifted']:>3} of {s['n_columns']}  "
              f"max {s['max_score']:.3f}  {columns}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
