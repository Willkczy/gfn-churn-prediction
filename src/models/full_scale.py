"""Does four times the data make XGBoost better? (IMPLEMENTATION_PLAN.md M9, step 4)

The rules are in `docs/full_scale_run.md`, section "Does more data help?". They were committed
before any model was trained on the 200K-user data. Three groups of models, all with the
unchanged `XGB_PARAMS` and the same five seeds, all scored on the same test users:

  full              all train users, early stopping on all val users
  quarter           one of four separate quarters of train, early stopping on the matching
                    quarter of val: what a 50K-user project has
  quarter_full_val  the same quarters of train, early stopping on all val users. Shows how much
                    of a difference comes from the larger val set alone

Run:
  uv run python -m src.models.full_scale --processed-dir data/full/processed
  uv run python -m src.models.full_scale --log        (MLflow, after the first command)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.resampling import RankedScores, percentile_range

from .comparison_config import COMPARISON_SEEDS
from .config import MODELS_DIR, PRECISION_FLOOR, XGB_PARAMS
from .data_loaders import load_xgb_split
from .evaluate import compute_metrics, recall_at_precision
from .tracking import log_run
from .xgboost_model import predict_proba, train_xgboost

DATA_VERSION = "v2.1-full"
DATA_ACCEPTANCE = "AUC band missed on v2 (XGBoost v2 test 0.9400, band 0.85-0.93), waived"
NAME = "xgboost_v2_1_full"  # files: models/<NAME>_*

N_PARTS = 4
PARTS_SEED = 42
GROUPS = ("full", "quarter", "quarter_full_val")
METRICS = ("pr_auc", "roc_auc", "recall_at_share")
N_RESAMPLES = 2_000
RESAMPLING_SEED = 20261227
INTERVAL = 0.95
_JOBS = 2  # `nt` gives a job about half of the 4 cores

Key = tuple[str, int, int]  # (group, part, seed); part is 0 for `full`


def split_parts(y: pd.Series, n_parts: int = N_PARTS, seed: int = PARTS_SEED) -> list[pd.Index]:
    """Split the users into separate parts of equal size with the same churn rate."""
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(n_parts)]
    for label in (1, 0):
        ids = y.index[y == label].to_numpy(copy=True)
        rng.shuffle(ids)
        for part, chunk in zip(parts, np.array_split(ids, n_parts)):
            part.append(chunk)
    return [pd.Index(np.concatenate(p), name=y.index.name) for p in parts]


def train_groups(
    train: tuple[pd.DataFrame, pd.Series],
    val: tuple[pd.DataFrame, pd.Series],
    seeds: tuple[int, ...] = COMPARISON_SEEDS,
) -> dict[Key, tuple]:
    """Return {(group, part, seed): (model, fit_info, val users used)}."""
    (X_train, y_train), (X_val, y_val) = train, val
    # `isin` keeps the row order of the split file; the row order affects subsampling.
    train_parts = [y_train.index.isin(ids) for ids in split_parts(y_train)]
    val_parts = [y_val.index.isin(ids) for ids in split_parts(y_val)]
    everyone, all_val = np.ones(len(y_train), bool), np.ones(len(y_val), bool)

    jobs = [("full", 0, everyone, all_val)]
    for k in range(N_PARTS):
        jobs.append(("quarter", k, train_parts[k], val_parts[k]))
        jobs.append(("quarter_full_val", k, train_parts[k], all_val))

    models = {}
    for group, part, rows, val_rows in jobs:
        for seed in seeds:
            clf, info = train_xgboost(
                X_train[rows], y_train[rows], X_val[val_rows], y_val[val_rows],
                {**XGB_PARAMS, "random_state": seed, "n_jobs": _JOBS},
            )
            models[group, part, seed] = (clf, info, y_val.index[val_rows])
    return models


def _mean_over_draws(samples: np.ndarray, parts: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """`samples` is (resamples, parts, seeds); average the drawn parts and seeds per resample."""
    row = np.arange(len(samples))[:, None, None]
    return samples[row, parts[:, :, None], seeds[:, None, :]].mean(axis=(1, 2))


def compare(
    y: np.ndarray,
    scores: dict[Key, np.ndarray],
    share: float,
    n_resamples: int = N_RESAMPLES,
) -> dict:
    """Mean score per group and the 95% range of the differences between groups.

    A range covers the test users, the seeds and, for the quarters, which users were in the
    training part. `share`: how many users to flag for `recall_at_share` (train churn rate).
    """
    seeds = sorted({k[2] for k in scores})
    parts = {g: sorted({k[1] for k in scores if k[0] == g}) for g in GROUPS}
    ranked = {k: RankedScores(y, p) for k, p in scores.items()}
    rng = np.random.default_rng(RESAMPLING_SEED)

    def table(weights: np.ndarray) -> dict[str, np.ndarray]:
        return {
            g: np.array(
                [[ranked[g, p, s].evaluate(weights, share) for s in seeds] for p in parts[g]]
            )
            for g in GROUPS
        }  # (parts, seeds, metrics)

    point = table(np.ones(len(y)))
    samples = {g: np.empty((n_resamples, *point[g].shape)) for g in GROUPS}
    for i in range(n_resamples):
        drawn = table(np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)))
        for g in GROUPS:
            samples[g][i] = drawn[g]

    def draw(n: int) -> np.ndarray:
        return rng.integers(0, n, (n_resamples, n))

    seed_draws = {"full": draw(len(seeds)), "quarter": draw(len(seeds))}
    part_draws = {"full": draw(1), "quarter": draw(N_PARTS)}
    # Same train users and same seeds as `quarter`, so the same draws.
    seed_draws["quarter_full_val"] = seed_draws["quarter"]
    part_draws["quarter_full_val"] = part_draws["quarter"]

    result = {"groups": {}, "differences": {}}
    for m, metric in enumerate(METRICS):
        means = {
            g: _mean_over_draws(samples[g][..., m], part_draws[g], seed_draws[g]) for g in GROUPS
        }
        for g in GROUPS:
            values = point[g][..., m]
            result["groups"].setdefault(g, {})[metric] = {
                "mean": float(values.mean()),
                "min": float(values.min()),
                "max": float(values.max()),
                "part_means": [float(v) for v in values.mean(axis=1)],
            }
        for a, b in (("full", "quarter"), ("full", "quarter_full_val"),
                     ("quarter_full_val", "quarter")):
            low, high = percentile_range(means[a] - means[b], INTERVAL)
            result["differences"].setdefault(f"{a} - {b}", {})[metric] = {
                "difference": float(point[a][..., m].mean() - point[b][..., m].mean()),
                "low": low,
                "high": high,
            }
    return result


def verdict(low: float, high: float) -> str:
    """The rule of `docs/full_scale_run.md` for the primary difference, full - quarter."""
    if low > 0:
        return "more data helps"
    if high < 0:
        return "more data hurts"
    return "no difference shown"


def _column(key: Key) -> str:
    group, part, seed = key
    return f"{group}_part{part}_seed{seed}"


def run(
    processed_dir: Path,
    models_dir: Path = MODELS_DIR,
    seeds: tuple[int, ...] = COMPARISON_SEEDS,
    n_resamples: int = N_RESAMPLES,
) -> dict:
    """Train all groups, score the test users once, save models, scores and the comparison."""
    results_path = models_dir / f"{NAME}_results.json"
    existing = sorted(p.name for p in models_dir.glob(f"{NAME}_*"))
    if existing:
        raise FileExistsError(f"Already trained and scored: {existing}. Test is scored once")

    train = load_xgb_split("train", processed_dir)
    val = load_xgb_split("val", processed_dir)
    models = train_groups(train, val, seeds)
    for key, (_, info, _) in models.items():
        print(f"{_column(key):<30} trees {info['n_estimators_used']:>3}  "
              f"val PR-AUC {info['val_metrics']['pr_auc']:.4f}", flush=True)

    X_test, y_test = load_xgb_split("test", processed_dir)
    y = y_test.to_numpy()
    scores = {key: predict_proba(clf, X_test) for key, (clf, _, _) in models.items()}

    per_model = {}
    for key, (clf, info, val_users) in models.items():
        y_val = val[1].loc[val_users].to_numpy()
        p_val = predict_proba(clf, val[0].loc[val_users])
        recall, threshold = recall_at_precision(y_val, p_val, PRECISION_FLOOR)
        per_model[_column(key)] = {
            "trees": info["n_estimators_used"],
            "scale_pos_weight": info["scale_pos_weight"],
            "val": {**compute_metrics(y_val, p_val, threshold), "recall_at_p75": recall},
            "test": compute_metrics(y, scores[key], threshold),
        }

    share = float(train[1].mean())
    result = {
        "data_version": DATA_VERSION,
        "data_acceptance": DATA_ACCEPTANCE,
        "users": {"train": len(train[1]), "val": len(val[1]), "test": len(y)},
        "churn_rate": {"train": share, "val": float(val[1].mean()), "test": float(y.mean())},
        "comparison": compare(y, scores, share, n_resamples),
        "models": per_model,
    }
    primary = result["comparison"]["differences"]["full - quarter"]["pr_auc"]
    result["verdict"] = verdict(primary["low"], primary["high"])

    models_dir.mkdir(parents=True, exist_ok=True)
    for key, (clf, _, _) in models.items():
        if key[0] == "full":
            clf.save_model(models_dir / f"{NAME}_seed{key[2]}.json")
    frame = pd.DataFrame({_column(k): p for k, p in scores.items()}, index=y_test.index)
    frame.insert(0, "y_true", y)
    frame.reset_index().to_parquet(models_dir / f"{NAME}_predictions.parquet", index=False)
    results_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def log(models_dir: Path = MODELS_DIR) -> list[str]:
    """One MLflow run per `full` model."""
    results_path = models_dir / f"{NAME}_results.json"
    saved = json.loads(results_path.read_text())
    run_ids = []
    for seed in COMPARISON_SEEDS:
        info = saved["models"][_column(("full", 0, seed))]
        run_ids.append(
            log_run(
                model_name=f"{NAME}_seed{seed}",
                params={
                    **XGB_PARAMS, "random_state": seed, "n_estimators_used": info["trees"],
                    "scale_pos_weight": info["scale_pos_weight"],
                },
                metrics={"val": info["val"], "test": info["test"]},
                artifacts=[models_dir / f"{NAME}_seed{seed}.json", results_path],
                tags={
                    "model": "xgboost", "data_version": DATA_VERSION,
                    "data_acceptance": DATA_ACCEPTANCE, "role": "full-scale",
                },
            )
        )
    return run_ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="XGBoost on 200K users against 50K.")
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--log", action="store_true", help="log the saved results to MLflow")
    args = parser.parse_args(argv)
    if args.log:
        print(f"{len(log())} runs logged")
        return
    if args.processed_dir is None:
        parser.error("--processed-dir is required")
    result = run(args.processed_dir)
    print(json.dumps({k: result[k] for k in ("users", "churn_rate", "comparison")}, indent=2))
    print("Verdict:", result["verdict"])


if __name__ == "__main__":
    main()
