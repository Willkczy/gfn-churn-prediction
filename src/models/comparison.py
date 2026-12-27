"""Train and freeze the models of the model comparison, then score the new test data.

The rules are in `docs/model_comparison_plan.md`, the settings in `comparison_config.py`. Run in
this order:

  uv run python -m src.models.comparison train
  uv run python -m src.models.comparison score
  uv run python -m src.evaluation.comparison_report        (compares the saved scores)

`train` uses train and val of `data/processed/` and writes the models under `models/` plus
`docs/model_comparison_frozen.json`: every choice made on val and a SHA-256 of every model file.
That file is committed before `score` runs. `score` refuses models that no longer match it and
runs only once. The old test split files are never opened.

That run is done and its frozen choices are in git, so `train` refuses to run again. To repeat it, give
all three commands the same `--output-dir DIR`: everything is written there and nothing saved is touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

from src.dataset.aggregation import LAST_COLS, MEAN_COLS, STATIC_COLS
from src.paths import REPO_ROOT

from .comparison_config import (
    COMPARISON_SEEDS,
    ENSEMBLE_PARTS,
    HOLDOUT_DIR,
    HOLDOUT_SEEDS,
    LOGREG_PARAMS,
    MODELS,
    PREFIX,
)
from .config import (
    DATA_VERSION,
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

FROZEN_PATH = REPO_ROOT / "docs" / "model_comparison_frozen.json"
DATA_ACCEPTANCE = "AUC band missed on v2 (XGBoost v2 test 0.9400, band 0.85-0.93), waived"
WEEKLY_COLS = MEAN_COLS + LAST_COLS  # the 28 features that change from week to week
_JOBS = 2  # `nt` gives a job about half of the 4 cores
OUTPUT_DIR_HELP = "folder for a repeated run (default: models/ and docs/, the saved comparison)"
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

def model_path(models_dir: Path, model: str, seed: int) -> Path:
    return models_dir / f"{PREFIX}_{model}_seed{seed}.{MODEL_SUFFIX[model]}"


def output_paths(output_dir: Path | None) -> dict[str, Path]:
    """Arguments for `train`, `score` and the report. None = the folders of the saved comparison."""
    if output_dir is None:
        return {"models_dir": MODELS_DIR, "frozen_path": FROZEN_PATH}
    return {"models_dir": output_dir, "frozen_path": output_dir / FROZEN_PATH.name}


def scaler_path(models_dir: Path) -> Path:
    return models_dir / f"{PREFIX}_lstm_scaler.joblib"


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
    frozen_path: Path = FROZEN_PATH,
    seeds: tuple[int, ...] = COMPARISON_SEEDS,
) -> dict:
    """Train everything on train/val, then save the models and all choices made on val."""
    existing = sorted(p.name for p in models_dir.glob(f"{PREFIX}_*"))
    if existing or frozen_path.exists():
        raise FileExistsError(f"Already trained: {existing or frozen_path}")

    train_set, scaler = load_inputs(processed_dir, ("train",))
    val_set, _ = load_inputs(processed_dir, ("val",), scaler)
    models, fit_info = _train_models(train_set, val_set, seeds)

    y_val = val_set.labels.to_numpy()
    single = predict_all(models, {}, val_set)
    weights = {}
    for seed in seeds:
        first, second = (single[part, seed].to_numpy() for part in ENSEMBLE_PARTS)
        weights[seed], _, _ = search_weight(y_val, first, second)
        fit_info["ensemble", seed] = {"w": weights[seed]}
    scores = predict_all(models, weights, val_set)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path(models_dir))
    files = {}
    for (name, seed), model in models.items():
        path = model_path(models_dir, name, seed)
        _save_model(model, name, path)
        files[path.name] = _sha256(path)
    files[scaler_path(models_dir).name] = _sha256(scaler_path(models_dir))

    frozen = {
        "data_version": DATA_VERSION,
        "data_acceptance": DATA_ACCEPTANCE,
        "seeds": list(seeds),
        "train_users": len(train_set.labels),
        "train_churn_rate": float(train_set.labels.mean()),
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
        "sha256": files,
    }
    _save_scores(models_dir / f"{PREFIX}_predictions_val.parquet", val_set.labels, scores)
    frozen_path.write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


# ---------------------------------------------------------------------------
# Step 2: score the new populations
# ---------------------------------------------------------------------------

def predictions_path(models_dir: Path, holdout_seed: int) -> Path:
    return models_dir / f"{PREFIX}_predictions_{holdout_seed}.parquet"


def _save_scores(path: Path, labels: pd.Series, scores: Scores) -> None:
    """One row per user, one column per model and seed (`xgb_seed42`)."""
    columns = {f"{name}_seed{seed}": p for (name, seed), p in scores.items()}
    frame = pd.DataFrame({"y_true": labels.astype(int), **columns}).rename_axis("user_id")
    frame.reset_index().to_parquet(path, index=False)


def load_frozen(frozen_path: Path, models_dir: Path) -> dict:
    """Read the frozen choices and check that every model file is still the frozen one."""
    frozen = json.loads(frozen_path.read_text())
    changed = [
        name for name, digest in frozen["sha256"].items() if _sha256(models_dir / name) != digest
    ]
    if changed:
        raise ValueError(f"Files differ from {frozen_path.name}: {changed}")
    return frozen


def score(
    holdout_dir: Path = HOLDOUT_DIR,
    models_dir: Path = MODELS_DIR,
    frozen_path: Path = FROZEN_PATH,
    holdout_seeds: tuple[int, ...] = HOLDOUT_SEEDS,
) -> None:
    """Score all users of every new population with the frozen models and save the scores."""
    frozen = load_frozen(frozen_path, models_dir)
    done = [s for s in holdout_seeds if predictions_path(models_dir, s).exists()]
    if done:
        raise FileExistsError(f"Already scored: {done}. The new test data is scored once")

    scaler = joblib.load(scaler_path(models_dir))
    models = {
        (name, seed): _load_model(name, model_path(models_dir, name, seed), scaler.n_features_in_)
        for name in MODELS
        if name in MODEL_SUFFIX
        for seed in frozen["seeds"]
    }
    weights = {seed: frozen["models"]["ensemble"][str(seed)]["w"] for seed in frozen["seeds"]}
    for holdout_seed in holdout_seeds:
        # The three split files of a new population are one test set here.
        folder = holdout_dir / f"seed_{holdout_seed}" / "processed"
        inputs, _ = load_inputs(folder, ("train", "val", "test"), scaler)
        scores = predict_all(models, weights, inputs)
        path = predictions_path(models_dir, holdout_seed)
        _save_scores(path, inputs.labels, scores)
        print(f"{holdout_seed}: {len(inputs.labels):,} users scored -> {path.name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train or score the compared models.")
    parser.add_argument("step", choices=["train", "score"])
    parser.add_argument("--output-dir", type=Path, help=OUTPUT_DIR_HELP)
    args = parser.parse_args(argv)
    paths = output_paths(args.output_dir)
    if args.step == "score":
        score(**paths)
        return
    for name, by_seed in train(**paths)["models"].items():
        for seed, info in by_seed.items():
            fitted = {k: v for k, v in info.items() if k not in ("val", "calibration")}
            val = {k: round(v, 4) for k, v in info["val"].items()}
            print(f"{name:<11} seed {seed:<3} {fitted} val {val}")


if __name__ == "__main__":
    main()
