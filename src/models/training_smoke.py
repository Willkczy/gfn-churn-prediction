"""Does the training path still work? A short XGBoost fit on a tiny dataset (M11, step 1).

This is a check of the code, not of a model. It trains with few trees on about 1,400 users,
scores the tiny dataset's own test users and fails if the scores are no better than a broken
pipeline would give. It saves nothing and logs nothing.

The floors were set before the first run. Models trained on 50K users reach ROC-AUC 0.94-0.95
and the churn rate is about 14%. The tiny test set has only about 40 churners, so its scores
move by several points from seed to seed; the floors leave room for that. Labels that do not
belong to the features give ROC-AUC 0.5 and a PR-AUC equal to the churn rate.

Run (the full sequence is in .github/workflows/training-smoke.yml):
  uv run python -m src.models.training_smoke --processed-dir DIR
Exit code 0 = above the floors, 1 = below.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .config import XGB_PARAMS
from .data_loaders import load_xgb_split
from .evaluate import compute_metrics
from .xgboost_model import predict_proba, train_xgboost

SMOKE_PARAMS = {**XGB_PARAMS, "n_estimators": 50, "early_stopping_rounds": 10, "n_jobs": 2}
MIN_ROC_AUC = 0.80
MIN_PR_AUC_LIFT = 2.0  # PR-AUC divided by the churn rate; random scores give 1

Split = tuple[pd.DataFrame, pd.Series]


def problems(metrics: dict) -> list[str]:
    """Return what is below its floor; empty if the smoke test passes."""
    base_rate = metrics["n_positive"] / metrics["n_samples"]
    found = []
    # `not >=` instead of `<`, so that NaN fails as well.
    if not metrics["roc_auc"] >= MIN_ROC_AUC:
        found.append(f"ROC-AUC {metrics['roc_auc']:.3f} is below {MIN_ROC_AUC}")
    if not metrics["pr_auc"] >= MIN_PR_AUC_LIFT * base_rate:
        found.append(
            f"PR-AUC {metrics['pr_auc']:.3f} is below {MIN_PR_AUC_LIFT:g} x churn rate "
            f"({base_rate:.3f})"
        )
    return found


def smoke_metrics(train: Split, val: Split, test: Split) -> dict:
    clf, info = train_xgboost(*train, *val, SMOKE_PARAMS)
    X_test, y_test = test
    metrics = compute_metrics(
        y_test.to_numpy(), predict_proba(clf, X_test), info["val_metrics"]["threshold"]
    )
    return {**metrics, "trees": info["n_estimators_used"], "n_train": len(train[1])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Short XGBoost fit with a sanity floor.")
    parser.add_argument("--processed-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    m = smoke_metrics(*(load_xgb_split(s, args.processed_dir) for s in ("train", "val", "test")))
    print(
        f"{m['n_train']:,} train users, {m['trees']} trees. {m['n_samples']} test users, "
        f"{m['n_positive']} churners: ROC-AUC {m['roc_auc']:.3f}, PR-AUC {m['pr_auc']:.3f}"
    )
    found = problems(m)
    for problem in found:
        print(f"FAIL  {problem}", file=sys.stderr)
    if not found:
        print("PASS  above both floors")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
