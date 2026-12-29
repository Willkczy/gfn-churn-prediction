"""Is a model trained two weeks later better than the one we have? (M11, step 3)

The rules are in docs/phase7_retraining.md, section "Rules, fixed before any result". They were
committed before the labels of the new window existed.

  old   the five saved models of the model comparison, trained on weeks 5-8 (labels weeks 9-10)
  new   the same settings and seeds, trained on weeks 7-10 (labels weeks 11-12)

Both score the same test users in the new window, once. Building the new window is described in
the document. Run:
  uv run python -m src.models.retraining --processed-dir DIR     (train, score, compare)
  uv run python -m src.models.retraining --log                   (MLflow, after the first command)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.evaluation.resampling import RankedScores, percentile_range
from src.paths import REPO_ROOT

from .comparison_config import COMPARISON_SEEDS
from .comparison_config import PREFIX as OLD_PREFIX
from .config import MODELS_DIR, PROCESSED_DIR, XGB_PARAMS
from .data_loaders import load_xgb_split
from .evaluate import compute_metrics, find_best_threshold
from .tracking import log_run
from .xgboost_model import predict_proba, train_xgboost

NAME = "retraining_v2_1"  # files: models/<NAME>_*
FROZEN = REPO_ROOT / "docs" / "model_comparison_frozen.json"
DATA_VERSION = "v2.1-feature-fix"
DATA_ACCEPTANCE = "AUC band missed on v2 (XGBoost v2 test 0.9400, band 0.85-0.93), waived"
TRAINED_ON = {"old": "weeks 5-8, labels 9-10", "new": "weeks 7-10, labels 11-12"}
SCORED_ON = "weeks 7-10, labels 11-12"

GROUPS = ("all", "still_playing")
METRICS = ("pr_auc", "roc_auc", "recall_at_share")
RULE = "rule"  # fewest sessions in the last two weeks
N_RESAMPLES = 2_000
RESAMPLING_SEED = 20261227
INTERVAL = 0.95
_JOBS = 2  # `nt` gives a job about half of the 4 cores


def load_old_models(
    models_dir: Path = MODELS_DIR, frozen_path: Path = FROZEN
) -> dict[int, xgb.XGBClassifier]:
    """The saved models, only if they are still the files that were frozen before scoring."""
    frozen = json.loads(frozen_path.read_text())["sha256"]
    models = {}
    for seed in COMPARISON_SEEDS:
        path = models_dir / f"{OLD_PREFIX}_xgb_seed{seed}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != frozen[path.name]:
            raise ValueError(f"{path.name} is not the frozen model")
        models[seed] = xgb.XGBClassifier()
        models[seed].load_model(path)
    return models


def require_same_split(processed_dir: Path, standard_dir: Path) -> None:
    """Otherwise the old model could have been trained on the users it is tested on.

    Checks the files that are trained on and scored here, not the LSTM files beside them.
    """
    seen: set[str] = set()
    for name in ("train", "val", "test"):
        new, standard = (
            pd.read_parquet(folder / f"xgboost_{name}.parquet", columns=[]).index
            for folder in (processed_dir, standard_dir)
        )
        if set(new) != set(standard):
            raise ValueError(f"{name}: not the users of {standard_dir}. Build with --split-from")
        if new.has_duplicates or not seen.isdisjoint(new):
            raise ValueError(f"{name}: a user appears twice, here or in another split")
        seen.update(new)


def require_later_window(processed_dir: Path, standard_dir: Path) -> None:
    """The new window starts two weeks later, so its weeks 1-2 are weeks 3-4 of the standard one.

    Compares the sessions of every user in those two weeks. This also fails if the two datasets
    come from different raw data.
    """
    new, standard = (
        pd.read_parquet(
            folder / "weekly_features.parquet",
            columns=["user_id", "week_num", "weekly_session_count"],
        ).pivot(index="user_id", columns="week_num", values="weekly_session_count")
        for folder in (processed_dir, standard_dir)
    )
    same_users = new.index.equals(standard.index)
    if not same_users or (new[[1, 2]].to_numpy() != standard[[3, 4]].to_numpy()).any():
        raise ValueError(
            f"{processed_dir} is not {standard_dir} two weeks later. Build with --obs-start-week 7"
        )


def recent_sessions(processed_dir: Path) -> pd.Series:
    """Sessions per user in the last two weeks of the observation window."""
    weekly = pd.read_parquet(
        processed_dir / "weekly_features.parquet",
        columns=["user_id", "week_num", "weekly_session_count"],
    )
    last_two = weekly[weekly["week_num"] > weekly["week_num"].max() - 2]
    return last_two.groupby("user_id")["weekly_session_count"].sum()


def compare(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    share: float,
    n_resamples: int = N_RESAMPLES,
) -> dict:
    """`scores`: {"old": (seeds, users), "new": (seeds, users), "rule": (1, users)}.

    The 95% range covers which users are in the test data (the same draw for every model) and
    the seeds (drawn separately for old and new, whose seeds have nothing in common).
    """
    ranked = {name: [RankedScores(y, s) for s in rows] for name, rows in scores.items()}
    rng = np.random.default_rng(RESAMPLING_SEED)

    def table(weights: np.ndarray, name: str) -> np.ndarray:  # (seeds, metrics)
        return np.array([r.evaluate(weights, share) for r in ranked[name]])

    ones = np.ones(len(y))
    point = {name: table(ones, name) for name in ranked}
    differences = np.empty((n_resamples, len(METRICS)))
    for i in range(n_resamples):
        weights = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
        means = {}
        for name in ("old", "new"):
            drawn = table(weights, name)
            means[name] = drawn[rng.integers(0, len(drawn), len(drawn))].mean(axis=0)
        differences[i] = means["new"] - means["old"]

    result = {"scores": {}, "new - old": {}}
    for m, metric in enumerate(METRICS):
        for name, values in point.items():
            result["scores"].setdefault(name, {})[metric] = {
                "mean": float(values[:, m].mean()),
                "min": float(values[:, m].min()),
                "max": float(values[:, m].max()),
            }
        low, high = percentile_range(differences[:, m], INTERVAL)
        result["new - old"][metric] = {
            "difference": float(point["new"][:, m].mean() - point["old"][:, m].mean()),
            "low": low, "high": high,
        }
    result["verdict"] = verdict(result["new - old"]["pr_auc"])
    return result


def verdict(difference: dict[str, float]) -> str:
    if difference["low"] > 0:
        return "better"
    if difference["high"] < 0:
        return "worse"
    return "no difference shown"


def replace_old_model(verdicts: dict[str, str]) -> bool:
    """Better for the users still playing and not worse for all users."""
    return verdicts["still_playing"] == "better" and verdicts["all"] != "worse"


def _best_threshold(clf: xgb.XGBClassifier, val: tuple[pd.DataFrame, pd.Series]) -> float:
    return find_best_threshold(val[1].to_numpy(), predict_proba(clf, val[0]))[0]


def run(
    processed_dir: Path,
    standard_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    frozen_path: Path = FROZEN,
    n_resamples: int = N_RESAMPLES,
) -> dict:
    """Train the new models, score both on the new window once, save everything."""
    existing = sorted(p.name for p in models_dir.glob(f"{NAME}_*"))
    if existing:
        raise FileExistsError(f"Already trained and scored: {existing}. Test is scored once")
    require_same_split(processed_dir, standard_dir)
    require_later_window(processed_dir, standard_dir)
    old = load_old_models(models_dir, frozen_path)

    train, val = (load_xgb_split(s, processed_dir) for s in ("train", "val"))
    new, trees = {}, {}
    for seed in COMPARISON_SEEDS:
        params = {**XGB_PARAMS, "random_state": seed, "n_jobs": _JOBS}
        new[seed], info = train_xgboost(*train, *val, params)
        trees[seed] = info["n_estimators_used"]
        print(f"new, seed {seed}: {trees[seed]} trees, "
              f"val PR-AUC {info['val_metrics']['pr_auc']:.4f}", flush=True)

    # Each model keeps the threshold it would be used with: chosen on val of its own window.
    old_val = load_xgb_split("val", standard_dir)
    thresholds = {
        "old": {s: _best_threshold(m, old_val) for s, m in old.items()},
        "new": {s: _best_threshold(m, val) for s, m in new.items()},
    }

    recent = recent_sessions(processed_dir)
    X_test, y_test = load_xgb_split("test", processed_dir)
    scores = {
        "old": np.array([predict_proba(m, X_test) for m in old.values()]),
        "new": np.array([predict_proba(m, X_test) for m in new.values()]),
        RULE: -recent.loc[X_test.index].to_numpy(dtype=float)[None, :],
    }
    members = {
        "test": {"all": np.ones(len(y_test), bool),
                 "still_playing": (recent.loc[X_test.index] > 0).to_numpy()},
        "train": {"all": np.ones(len(train[1]), bool),
                  "still_playing": (recent.loc[train[1].index] > 0).to_numpy()},
    }

    y = y_test.to_numpy()
    result: dict = {
        "data_version": DATA_VERSION, "data_acceptance": DATA_ACCEPTANCE,
        "trained_on": TRAINED_ON, "scored_on": SCORED_ON, "groups": {}, "models": {},
    }
    for group in GROUPS:
        inside = members["test"][group]
        share = float(train[1][members["train"][group]].mean())
        result["groups"][group] = {
            "users": int(inside.sum()), "churners": int(y[inside].sum()),
            "churn_rate": float(y[inside].mean()), "flagged_share": share,
            **compare(y[inside], {k: v[:, inside] for k, v in scores.items()}, share, n_resamples),
        }
    verdicts = {g: result["groups"][g]["verdict"] for g in GROUPS}
    result["replace_old_model"] = replace_old_model(verdicts)

    for age, models in (("old", old), ("new", new)):
        for i, (seed, clf) in enumerate(models.items()):
            result["models"][f"{age}_seed{seed}"] = {
                "trees": trees[seed] if age == "new" else int(clf.best_iteration) + 1,
                **{
                    group: compute_metrics(
                        y[members["test"][group]], scores[age][i][members["test"][group]],
                        thresholds[age][seed],
                    )
                    for group in GROUPS
                },
            }

    models_dir.mkdir(parents=True, exist_ok=True)
    for seed, clf in new.items():
        clf.save_model(models_dir / f"{NAME}_xgb_seed{seed}.json")
    frame = pd.DataFrame(
        {"y_true": y, "still_playing": members["test"]["still_playing"], RULE: scores[RULE][0]},
        index=y_test.index,
    )
    for age, models in (("old", old), ("new", new)):
        for i, seed in enumerate(models):
            frame[f"{age}_seed{seed}"] = scores[age][i]
    frame.reset_index().to_parquet(models_dir / f"{NAME}_predictions.parquet", index=False)
    (models_dir / f"{NAME}_results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def log(models_dir: Path = MODELS_DIR) -> list[str]:
    """One MLflow run per model, old and new, with the scores on the new window."""
    results_path = models_dir / f"{NAME}_results.json"
    saved = json.loads(results_path.read_text())
    run_ids = []
    for age in ("old", "new"):
        prefix = OLD_PREFIX if age == "old" else NAME
        for seed in COMPARISON_SEEDS:
            info = saved["models"][f"{age}_seed{seed}"]
            run_ids.append(
                log_run(
                    model_name=f"{NAME}_{age}_seed{seed}",
                    params={**XGB_PARAMS, "random_state": seed, "n_estimators_used": info["trees"]},
                    metrics={f"test_{g}": info[g] for g in GROUPS},
                    artifacts=[models_dir / f"{prefix}_xgb_seed{seed}.json", results_path],
                    tags={
                        "model": "xgboost", "role": "retraining-simulation", "age": age,
                        "trained_on": TRAINED_ON[age], "scored_on": SCORED_ON,
                        "data_version": DATA_VERSION, "data_acceptance": DATA_ACCEPTANCE,
                        "replace_old_model": str(saved["replace_old_model"]),
                    },
                )
            )
    return run_ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Old model against one trained two weeks later.")
    parser.add_argument("--processed-dir", type=Path, help="dataset of the new window")
    parser.add_argument("--log", action="store_true", help="log the saved results to MLflow")
    args = parser.parse_args(argv)
    if args.log:
        print(f"{len(log())} runs logged")
        return
    if args.processed_dir is None:
        parser.error("--processed-dir is required")
    result = run(args.processed_dir)
    print(json.dumps(result["groups"], indent=2))
    print("Replace the old model:", result["replace_old_model"])


if __name__ == "__main__":
    main()
