"""Train and freeze the models of a model comparison, then score the new test data.

The rules are in `docs/model_comparison_plan.md`, the settings in `comparison_config.py`. Run in
this order:

  uv run python -m src.models.comparison train
  uv run python -m src.models.comparison score
  uv run python -m src.evaluation.comparison_report        (compares the saved scores)

`train` uses train and val of `data/processed/` and writes the models under `models/` plus
`docs/model_comparison_frozen.json`: every choice made on val and a SHA-256 of every model file.
That file is committed before `score` runs. `score` refuses models that no longer match it and
runs only once. If one of them stops halfway, give the same command again; `score` then finishes with
the populations it was started with and no others. The test split files of the training data are never
opened.

Without `--comparison` this is the comparison on v2.1. That run is done and its frozen choices are in git,
so `train` refuses to run again. To repeat it, give all three commands the same `--output-dir DIR`:
everything is written there and nothing saved is touched. The data has to be v2.1 then as well.

The comparison on v3 (`tasks/next-data-version/spec.md`, "Comparison") names its data on the command line.
BUILD has `raw/` and `processed/`, HOLDOUT has `seed_A/raw`, `seed_A/processed` and the same for B:

  uv run python -m src.models.comparison train --comparison v3 --data-dir BUILD
  uv run python -m src.models.comparison score --comparison v3 --holdout-dir HOLDOUT --holdout-seeds A B
  uv run python -m src.evaluation.comparison_report --comparison v3 --data-dir BUILD \\
      --holdout-dir HOLDOUT --holdout-seeds A B
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from joblib import Parallel, delayed, parallel_config
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset.aggregation import LAST_COLS, MEAN_COLS, STATIC_COLS, XGB_FEATURE_COLS
from src.paths import RAW_DIR

from .comparison_config import (
    COMPARISONS,
    ENSEMBLE_PARTS,
    HOLDOUT_DIR,
    LOGREG_PARAMS,
    MODELS,
    N_HOLDOUTS,
    V2_1,
    Comparison,
)
from .config import (
    LSTM_PARAMS,
    MODELS_DIR,
    PRECISION_FLOOR,
    PROCESSED_DIR,
    XGB_PARAMS,
)
from .data_loaders import load_lstm_split, load_xgb_split
from .ensemble import blend, search_weight
from .evaluate import recall_at_precision
from .lstm_model import ChurnLSTM, train_lstm
from .lstm_model import predict_proba as predict_lstm
from .xgboost_model import train_xgboost

WEEKLY_COLS = MEAN_COLS + LAST_COLS  # the 28 features that change from week to week
_JOBS = 2  # `nt` gives a job about half of the 4 cores
MODEL_SUFFIX = {"logreg": "joblib", "xgb": "json", "xgb_weekly": "json", "lstm": "pt"}

Scores = dict[tuple[str, int], pd.Series]  # (model, seed) -> score per user_id


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Inputs:
    """The same users in the three formats. Labels and all scores are indexed by user_id."""

    labels: pd.Series
    flat: pd.DataFrame  # logreg and xgb
    weekly: pd.DataFrame  # xgb_weekly, same row order as `flat`
    sequence: np.ndarray  # lstm, (users, 4, features), scaled
    sequence_ids: np.ndarray  # row order of `sequence`


def weekly_table(weekly_features: pd.DataFrame, user_ids: pd.Index) -> pd.DataFrame:
    """One row per user: every weekly feature once per calendar week, static features once.

    Missing values stay missing; XGBoost handles them.
    """
    expected = {"user_id", "week_num", *WEEKLY_COLS, *STATIC_COLS}
    if set(weekly_features.columns) != expected:
        raise ValueError(f"Unexpected columns: {set(weekly_features.columns) ^ expected}")

    rows = weekly_features[weekly_features["user_id"].isin(user_ids)]
    by_week = rows.pivot(index="user_id", columns="week_num", values=WEEKLY_COLS)
    # week_num 1-4 is calendar week 5-8 (configs/temporal_conventions.md, section 2)
    by_week.columns = [f"{feature}_w{week_num + 4}" for feature, week_num in by_week.columns]
    static = rows[rows["week_num"] == 4].set_index("user_id")[STATIC_COLS]
    return by_week.join(static).loc[user_ids]


def load_inputs(
    processed_dir: Path, splits: tuple[str, ...], scaler: StandardScaler | None = None
) -> tuple[Inputs, StandardScaler]:
    """Load the named splits as one set of users. Without `scaler`, one is fitted on them."""
    flat, labels = (
        pd.concat(parts) for parts in zip(*(load_xgb_split(s, processed_dir) for s in splits))
    )
    if len(splits) > 1 and scaler is None:
        raise ValueError("Fit the scaler on the train split alone")
    sequences = []
    for split in splits:
        *arrays, scaler = load_lstm_split(split, scaler=scaler, processed_dir=processed_dir)
        sequences.append(arrays[:3])
    sequence, y, ids = (np.concatenate(parts) for parts in zip(*sequences))

    if labels.index.has_duplicates or set(ids) != set(labels.index) or len(ids) != len(labels):
        raise ValueError("The two formats do not hold the same users")
    if (labels.loc[ids].to_numpy() != y).any():
        raise ValueError("The two formats disagree on a label")

    weekly = weekly_table(
        pd.read_parquet(processed_dir / "weekly_features.parquet"), labels.index
    )
    return Inputs(labels, flat, weekly, sequence, ids), scaler


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def train_logreg(X: pd.DataFrame, y: pd.Series, seed: int) -> Pipeline:
    """Fill with the train median, add "was missing" columns, scale, fit."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(**LOGREG_PARAMS, random_state=seed),
    ).fit(X, y)


def predict(model_name: str, model: object, inputs: Inputs) -> pd.Series:
    """Churn score per user of a single model, in the order of `inputs.labels`."""
    if model_name == "lstm":
        score = pd.Series(predict_lstm(model, inputs.sequence), index=inputs.sequence_ids)
        return score.loc[inputs.labels.index]
    X = inputs.weekly if model_name == "xgb_weekly" else inputs.flat
    return pd.Series(model.predict_proba(X)[:, 1], index=inputs.labels.index)


def predict_all(models: dict[tuple[str, int], object], weights: dict[int, float], inputs: Inputs):
    """Scores of all models, the ensembles included. `weights` maps seed -> share of XGBoost."""
    scores = {key: predict(key[0], model, inputs) for key, model in models.items()}
    for seed, w in weights.items():
        first, second = (scores[part, seed] for part in ENSEMBLE_PARTS)
        scores["ensemble", seed] = pd.Series(blend(first, second, w), index=first.index)
    return scores


def _log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_calibration(y_val: np.ndarray, p_val: np.ndarray) -> dict[str, float]:
    """Logistic regression on the log-odds of the score (Platt scaling). Pass val data only."""
    # C=1e6 switches the penalty off in practice; one variable needs none.
    clf = LogisticRegression(C=1e6).fit(_log_odds(p_val).reshape(-1, 1), y_val)
    slope, intercept = float(clf.coef_[0, 0]), float(clf.intercept_[0])
    if slope <= 0:
        raise ValueError(f"Calibration would reverse the ranking (slope {slope})")
    return {"slope": slope, "intercept": intercept}


def calibrate(p: np.ndarray, calibration: dict[str, float]) -> np.ndarray:
    z = calibration["slope"] * _log_odds(p) + calibration["intercept"]
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------------------
# Step 1: train and freeze
# ---------------------------------------------------------------------------

def model_path(models_dir: Path, model: str, seed: int, setup: Comparison = V2_1) -> Path:
    return models_dir / f"{setup.prefix}_{model}_seed{seed}.{MODEL_SUFFIX[model]}"


def output_paths(output_dir: Path | None, setup: Comparison = V2_1) -> dict[str, Path]:
    """Arguments for `train`, `score` and the report. None = the folders of the saved comparison."""
    if output_dir is None:
        return {"models_dir": MODELS_DIR, "frozen_path": setup.frozen_path}
    return {"models_dir": output_dir, "frozen_path": output_dir / setup.frozen_path.name}


def scaler_path(models_dir: Path, setup: Comparison = V2_1) -> Path:
    return models_dir / f"{setup.prefix}_lstm_scaler.joblib"


def weekly_counts(processed_dir: Path) -> pd.DataFrame:
    """The number of sessions of every user in each of weeks 5-8, users outside the splits included."""
    return pd.read_parquet(
        processed_dir / "weekly_features.parquet",
        columns=["user_id", "week_num", "weekly_session_count"],
    )


def _digest(user_ids: pd.Series | pd.Index, values: pd.DataFrame | np.ndarray) -> str:
    """The same for the same numbers of the same users, whatever their type and order in the file."""
    ids = np.asarray(user_ids).astype(str)
    order = np.argsort(ids, kind="stable")
    numbers = np.asarray(values, dtype=np.float64)[order] + 0.0  # turns -0.0 into 0.0
    numbers[np.isnan(numbers)] = np.nan  # there are several bit patterns for it
    return hashlib.sha256("\n".join(ids[order]).encode() + numbers.tobytes()).hexdigest()


def fingerprint(counts: pd.DataFrame) -> str:
    """Tells one generated population from another, wherever it is stored and whatever it is called."""
    rows = counts.astype({"week_num": float}).sort_values("week_num")
    return _digest(rows["user_id"], rows[["week_num", "weekly_session_count"]])


def data_fingerprint(inputs: Inputs) -> str:
    """Everything the models and the saved scores use of a population."""
    ids = inputs.labels.index
    sequence = inputs.sequence[pd.Index(inputs.sequence_ids).get_indexer(ids)]
    return _digest(ids, np.column_stack([
        inputs.labels, inputs.flat.loc[ids], inputs.weekly.loc[ids], sequence.reshape(len(ids), -1)
    ]))


def require_data_version(
    folder: Path, counts: pd.DataFrame, labels: pd.Series, setup: Comparison, complete: bool
) -> None:
    """`labels` are the users of the splits; `complete` if these are all splits.

    Since v3 the splits hold only the users who played in weeks 7-8. Before, they held everybody.
    """
    played = counts[(counts["week_num"] >= 3) & (counts["weekly_session_count"] > 0)]["user_id"]
    inactive = set(labels.index) - set(played)
    if setup.is_v3 and inactive:
        raise ValueError(
            f"{folder} was not built as v3: {len(inactive):,} users without a session in weeks 7-8 "
            "are in the splits"
        )
    if not setup.is_v3 and not inactive:
        raise ValueError(
            f"{folder} is not {setup.data_version}: no user without a session in weeks 7-8 is in the "
            "splits, as in a v3 build. Use --comparison v3"
        )
    missing = set(played if setup.is_v3 else counts["user_id"]) - set(labels.index)
    if complete and missing:
        raise ValueError(
            f"{folder} was not built as {setup.data_version}: {len(missing):,} users are missing in "
            "the splits"
        )


def require_training_data(processed_dir: Path, labels: pd.Series, frozen: dict) -> None:
    """The report must use the data that the frozen models were trained on. `labels`: its train split."""
    # The frozen file of v2.1 is older than the fingerprint.
    recorded = frozen.get("train_data_fingerprint")
    same = len(labels) == frozen["train_users"] and np.isclose(
        labels.mean(), frozen["train_churn_rate"], rtol=1e-12
    )
    if not same or (recorded and recorded != fingerprint(weekly_counts(processed_dir))):
        raise ValueError(f"{processed_dir} is not the data that the frozen models were trained on")


# ---------------------------------------------------------------------------
# One run at a time, and what is left if it stops
#
# Every file is written under a hidden name beside its place and then renamed, so a visible file is
# always complete. The next run overwrites hidden files that are left.
# ---------------------------------------------------------------------------

@contextmanager
def only_run_in(models_dir: Path) -> Iterator[None]:
    """Refuse a second run in the same folder. The system ends the lock with the process, so nothing
    is left after a crash."""
    folder = os.open(models_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another run is training or scoring in {models_dir}") from None
        yield
    finally:
        os.close(folder)


def hidden(path: Path) -> Path:
    return path.with_name(f".{path.name}")


def publish(path: Path) -> None:
    """Give a complete file its real name, in one step and only once it is on the disk."""
    with open(hidden(path), "rb") as file:
        os.fsync(file.fileno())
    os.replace(hidden(path), path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _train_models(
    train: Inputs, val: Inputs, seeds: tuple[int, ...]
) -> tuple[dict[tuple[str, int], object], dict[tuple[str, int], dict]]:
    models, fit_info = {}, {}
    for seed in seeds:
        clf = train_logreg(train.flat, train.labels, seed)
        models["logreg", seed] = clf
        fit_info["logreg", seed] = {"iterations": int(clf[-1].n_iter_[0])}
        for name in ("xgb", "xgb_weekly"):
            X_train, X_val = (i.weekly if name == "xgb_weekly" else i.flat for i in (train, val))
            params = {**XGB_PARAMS, "random_state": seed, "n_jobs": _JOBS}
            models[name, seed], info = train_xgboost(
                X_train, train.labels, X_val, val.labels, params
            )
            fit_info[name, seed] = {"trees": info["n_estimators_used"]}

    data = {
        name: {"X": i.sequence, "y": i.labels.loc[i.sequence_ids].to_numpy(np.float32)}
        for name, i in (("train", train), ("val", val))
    }
    # As in notebooks/phase4_lstm.ipynb: one thread per model, so that results repeat exactly.
    with parallel_config(
        backend="loky", n_jobs=_JOBS, inner_max_num_threads=1, max_nbytes=None
    ):
        trained = Parallel()(delayed(train_lstm)(data, seed=seed) for seed in seeds)
    for seed, (model, info) in zip(seeds, trained):
        models["lstm", seed] = model
        fit_info["lstm", seed] = {k: info[k] for k in ("best_epoch", "epochs_run")}
    return models, fit_info


def _save_model(model: object, name: str, path: Path) -> None:
    if name == "logreg":
        joblib.dump(model, path)
    elif name == "lstm":
        torch.save(model.state_dict(), path)
    else:
        model.save_model(path)


def _load_model(name: str, path: Path, n_sequence_features: int) -> object:
    if name == "logreg":
        return joblib.load(path)
    if name == "lstm":
        model = ChurnLSTM(n_features=n_sequence_features, **LSTM_PARAMS)
        model.load_state_dict(torch.load(path, weights_only=True))
        return model.eval()
    clf = xgb.XGBClassifier()
    clf.load_model(path)
    return clf


def _val_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_at_p75": recall_at_precision(y, p, PRECISION_FLOOR)[0],
    }


def train(
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    frozen_path: Path | None = None,  # None = where `setup` keeps it
    seeds: tuple[int, ...] | None = None,  # None = those of `setup`
    setup: Comparison = V2_1,
) -> dict:
    """Train everything on train/val, then save the models and all choices made on val."""
    frozen_path = frozen_path or setup.frozen_path
    seeds = seeds or setup.seeds

    def refuse_if_done() -> None:
        # The frozen file gets its name last. Until then its hidden file shows that the models
        # belong to a run that stopped; it can be trained again, nobody can have scored with it.
        existing = sorted(p.name for p in models_dir.glob(f"{setup.prefix}_*"))
        if frozen_path.exists() or (existing and not hidden(frozen_path).exists()):
            raise FileExistsError(f"Already trained: {existing or frozen_path}")

    refuse_if_done()  # before the folder is created
    models_dir.mkdir(parents=True, exist_ok=True)
    with only_run_in(models_dir):
        refuse_if_done()  # another run may have finished in between
        return _train(processed_dir, models_dir, frozen_path, seeds, setup)


def _train(
    processed_dir: Path, models_dir: Path, frozen_path: Path, seeds: tuple[int, ...], setup: Comparison
) -> dict:
    train_set, scaler = load_inputs(processed_dir, ("train",))
    val_set, _ = load_inputs(processed_dir, ("val",), scaler)
    counts = weekly_counts(processed_dir)
    trained_on = pd.concat([train_set.labels, val_set.labels])
    require_data_version(processed_dir, counts, trained_on, setup, complete=False)
    models, fit_info = _train_models(train_set, val_set, seeds)

    y_val = val_set.labels.to_numpy()
    single = predict_all(models, {}, val_set)
    weights = {}
    for seed in seeds:
        first, second = (single[part, seed].to_numpy() for part in ENSEMBLE_PARTS)
        weights[seed], _, _ = search_weight(y_val, first, second)
        fit_info["ensemble", seed] = {"w": weights[seed]}
    scores = predict_all(models, weights, val_set)

    frozen = {
        "data_version": setup.data_version,
        "data_acceptance": setup.data_acceptance,
        "seeds": list(seeds),
        "train_users": len(train_set.labels),
        "train_churn_rate": float(train_set.labels.mean()),
        "train_data_fingerprint": fingerprint(counts),
        "models": {
            name: {
                str(seed): {
                    **fit_info[name, seed],
                    "val": _val_metrics(y_val, scores[name, seed].to_numpy()),
                    "calibration": fit_calibration(y_val, scores[name, seed].to_numpy()),
                }
                for seed in seeds
            }
            for name in MODELS
        },
    }
    paths = {key: model_path(models_dir, *key, setup) for key in models}
    for (name, seed), model in models.items():
        _save_model(model, name, hidden(paths[name, seed]))
    joblib.dump(scaler, hidden(scaler_path(models_dir, setup)))
    files = [*paths.values(), scaler_path(models_dir, setup)]
    frozen["sha256"] = {path.name: _sha256(hidden(path)) for path in files}
    files.append(predictions_path(models_dir, "val", setup))
    _save_scores(hidden(files[-1]), val_set.labels, scores)
    hidden(frozen_path).write_text(json.dumps(frozen, indent=2) + "\n")
    for path in [*files, frozen_path]:
        publish(path)
    return frozen


# ---------------------------------------------------------------------------
# Step 2: score the new populations
# ---------------------------------------------------------------------------

def predictions_path(models_dir: Path, which: int | str, setup: Comparison = V2_1) -> Path:
    """`which` is the generator seed of a population, or "val"."""
    return models_dir / f"{setup.prefix}_predictions_{which}.parquet"


def check_holdout_seeds(
    holdout_seeds: tuple[int, ...] | None, setup: Comparison = V2_1
) -> tuple[int, ...]:
    """The populations to use: those given, else those of `setup`. Refuses what `setup` forbids.

    Always in ascending order, so that the results do not depend on the order on the command line.
    """
    seeds = tuple(sorted(holdout_seeds or setup.holdout_seeds or ()))
    forbidden = sorted(set(seeds) & set(setup.forbidden_holdout_seeds))
    if forbidden:
        raise ValueError(f"Generator seeds {forbidden} are already used and must not be scored")
    if setup.holdout_seeds and seeds != tuple(sorted(setup.holdout_seeds)):
        raise ValueError(
            f"The populations of {setup.data_version} are {setup.holdout_seeds}, not {seeds}"
        )
    if setup.is_v3 and (len(seeds) != N_HOLDOUTS or len(set(seeds)) != N_HOLDOUTS):
        raise ValueError(f"Give the generator seeds of {N_HOLDOUTS} different populations: {seeds}")
    return seeds


def _save_scores(path: Path, labels: pd.Series, scores: Scores) -> None:
    """One row per user, one column per model and seed (`xgb_seed42`)."""
    columns = {f"{name}_seed{seed}": p for (name, seed), p in scores.items()}
    frame = pd.DataFrame({"y_true": labels.astype(int), **columns}).rename_axis("user_id")
    frame.reset_index().to_parquet(path, index=False)


def read_frozen(frozen_path: Path, setup: Comparison = V2_1) -> dict:
    """Read the frozen choices and check that they belong to `setup` and are complete."""
    frozen = json.loads(frozen_path.read_text())
    if frozen["data_version"] != setup.data_version:
        raise ValueError(
            f"{frozen_path} is for {frozen['data_version']}, not for {setup.data_version}"
        )
    if tuple(frozen["seeds"]) != setup.seeds:
        raise ValueError(f"{frozen_path} has the seeds {frozen['seeds']}, not {list(setup.seeds)}")
    files = {model_path(Path(), name, s, setup).name for name in MODEL_SUFFIX for s in setup.seeds}
    files.add(scaler_path(Path(), setup).name)
    if set(frozen["sha256"]) != files:
        wrong = sorted(files ^ set(frozen["sha256"]))
        raise ValueError(f"{frozen_path} does not list exactly the model files, see {wrong[:3]}")
    return frozen


def load_frozen(frozen_path: Path, models_dir: Path, setup: Comparison = V2_1) -> dict:
    """Read the frozen choices and check that every model file is still the frozen one."""
    frozen = read_frozen(frozen_path, setup)
    changed = [
        name for name, digest in frozen["sha256"].items() if _sha256(models_dir / name) != digest
    ]
    if changed:
        raise ValueError(f"Files differ from {frozen_path.name}: {changed}")
    return frozen


def score(
    holdout_dir: Path = HOLDOUT_DIR,
    models_dir: Path = MODELS_DIR,
    frozen_path: Path | None = None,  # None = where `setup` keeps it
    holdout_seeds: tuple[int, ...] | None = None,  # None = those of `setup`
    setup: Comparison = V2_1,
) -> None:
    """Score all users of every new population with the frozen models and save the scores.

    Before the first prediction, the populations and their data are written down. From then on only
    these can be scored in `models_dir`. If a run stops, the next one scores what is missing.
    """
    holdout_seeds = check_holdout_seeds(holdout_seeds, setup)
    frozen_path = frozen_path or setup.frozen_path
    with only_run_in(models_dir):
        if not frozen_path.exists():
            raise FileNotFoundError(f"{frozen_path} is missing: `train` has not finished. Run it (again)")
        frozen = load_frozen(frozen_path, models_dir, setup)
        started = _started_populations(models_dir, setup)
        if started and set(started) != {str(s) for s in holdout_seeds}:
            raise FileExistsError(f"Scoring was started with {list(started)} and can only go on with these")

        populations, models, weights = _load_populations(holdout_dir, models_dir, frozen, holdout_seeds, setup)
        data = {str(s): data_fingerprint(inputs) for s, inputs in populations.items()}
        changed = [s for s in started or {} if started[s] != data[s]]
        if changed:
            raise FileExistsError(f"Scoring was started with other data for {changed}")
        if not started:
            record = record_path(models_dir, setup)
            hidden(record).write_text(json.dumps(data, indent=2) + "\n")
            publish(record)

        for holdout_seed, inputs in populations.items():
            path = predictions_path(models_dir, holdout_seed, setup)
            if path.exists():
                print(f"{holdout_seed}: scored before, kept -> {path.name}")
                continue
            _save_scores(hidden(path), inputs.labels, predict_all(models, weights, inputs))
            publish(path)
            print(f"{holdout_seed}: {len(inputs.labels):,} users scored -> {path.name}")


def record_path(models_dir: Path, setup: Comparison = V2_1) -> Path:
    """{generator seed: fingerprint of the data} of the populations that are or were being scored."""
    return models_dir / f"{setup.prefix}_scored_populations.json"


def _started_populations(models_dir: Path, setup: Comparison) -> dict[str, str] | None:
    """The record of a run that stopped, None if nothing was scored. Refuses if all is scored."""
    val = predictions_path(models_dir, "val", setup)
    done = {p for p in models_dir.glob(predictions_path(models_dir, "*", setup).name) if p != val}
    record = record_path(models_dir, setup)
    started = json.loads(record.read_text()) if record.exists() else None
    # The scores of v2.1 are older than the record. Without one, nothing is left to finish.
    missing = {predictions_path(models_dir, s, setup) for s in started or {}} - done
    if done and not missing:
        names = sorted(p.name for p in done)
        raise FileExistsError(f"Already scored: {names}. The new test data is scored once")
    return started


def _load_populations(
    holdout_dir: Path, models_dir: Path, frozen: dict, holdout_seeds: tuple[int, ...], setup: Comparison
) -> tuple[dict[int, Inputs], dict[tuple[str, int], object], dict[int, float]]:
    """All populations, models and ensemble weights. Everything that can be wrong with a population
    has to be found here: after the first prediction it cannot be replaced any more."""
    scaler = joblib.load(scaler_path(models_dir, setup))
    models = {
        (name, seed): _load_model(
            name, model_path(models_dir, name, seed, setup), scaler.n_features_in_
        )
        for name in MODELS
        if name in MODEL_SUFFIX
        for seed in frozen["seeds"]
    }
    weights = {seed: frozen["models"]["ensemble"][str(seed)]["w"] for seed in frozen["seeds"]}
    populations = {}
    # v2.1 was frozen without a fingerprint, and its populations are fixed.
    known = {frozen["train_data_fingerprint"]: "the training data"} if setup.is_v3 else {}
    for holdout_seed in holdout_seeds:
        # The three split files of a new population are one test set here.
        folder = holdout_dir / f"seed_{holdout_seed}" / "processed"
        counts = weekly_counts(folder)
        same_as = known.setdefault(fingerprint(counts), f"population {holdout_seed}")
        if same_as != f"population {holdout_seed}":
            raise ValueError(f"{folder} holds the same users and sessions as {same_as}")
        inputs, _ = load_inputs(folder, ("train", "val", "test"), scaler)
        require_data_version(folder, counts, inputs.labels, setup, complete=True)
        if list(inputs.flat.columns) != XGB_FEATURE_COLS:
            raise ValueError(f"{folder}: the XGBoost files do not have the expected columns")
        if np.isinf(inputs.flat).any(axis=None) or np.isinf(inputs.weekly).any(axis=None):
            raise ValueError(f"{folder}: infinite values in the features")
        if not np.isfinite(inputs.sequence).all():
            raise ValueError(f"{folder}: missing or infinite values in the LSTM files")
        populations[holdout_seed] = inputs
    return populations, models, weights


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The options that `train`, `score` and the report share."""
    parser.add_argument(
        "--comparison", choices=list(COMPARISONS), default="v2.1", help="default: %(default)s"
    )
    parser.add_argument(
        "--data-dir", type=Path,
        help="dataset the models are trained on, with raw/ and processed/ (v2.1: default data/)",
    )
    parser.add_argument(
        "--holdout-dir", type=Path,
        help="folder with the populations, seed_<seed>/ each (v2.1: default scratch/holdout/)",
    )
    parser.add_argument(
        "--holdout-seeds", type=int, nargs="+", metavar="SEED",
        help="generator seeds of the populations (v2.1: always 1001 1002)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="folder for a repeated run (default: models/ and docs/, the saved comparison)",
    )


def require_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *names: str
) -> Comparison:
    """The chosen comparison. v3 has no default data, so the step's options must be given."""
    setup = COMPARISONS[args.comparison]
    missing = [f"--{n.replace('_', '-')}" for n in names if getattr(args, n) is None]
    if setup.is_v3 and missing:
        parser.error(f"--comparison {args.comparison} needs {', '.join(missing)}")
    return setup


def data_dirs(data_dir: Path | None) -> tuple[Path, Path]:
    """(raw, processed) of the training data."""
    return (RAW_DIR, PROCESSED_DIR) if data_dir is None else (data_dir / "raw", data_dir / "processed")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train or score the compared models.")
    parser.add_argument("step", choices=["train", "score"])
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.step == "score":
        setup = require_arguments(parser, args, "holdout_dir", "holdout_seeds")
        score(
            holdout_dir=args.holdout_dir or HOLDOUT_DIR, holdout_seeds=args.holdout_seeds,
            setup=setup, **output_paths(args.output_dir, setup),
        )
        return
    setup = require_arguments(parser, args, "data_dir")
    frozen = train(
        processed_dir=data_dirs(args.data_dir)[1], setup=setup,
        **output_paths(args.output_dir, setup),
    )
    for name, by_seed in frozen["models"].items():
        for seed, info in by_seed.items():
            fitted = {k: v for k, v in info.items() if k not in ("val", "calibration")}
            val = {k: round(v, 4) for k, v in info["val"].items()}
            print(f"{name:<11} seed {seed:<3} {fitted} val {val}")


if __name__ == "__main__":
    main()
