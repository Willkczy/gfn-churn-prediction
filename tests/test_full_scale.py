"""Comparison of XGBoost trained on 200K and on 50K users (src/models/full_scale.py)."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models import full_scale
from src.models.full_scale import GROUPS, N_PARTS, compare, run, split_parts, verdict

SEEDS = (0, 1)


def _write_splits(folder, sizes, rng):
    start = 0
    for split, n in sizes.items():
        y = (rng.random(n) < 0.2).astype(int)
        frame = pd.DataFrame(
            {"a": 4 * y + rng.normal(size=n), "b": 4 * y + rng.normal(size=n), "churn": y},
            index=pd.Index([f"U{i:06d}" for i in range(start, start + n)], name="user_id"),
        )
        frame.to_parquet(folder / f"xgboost_{split}.parquet")
        start += n


def _scores(y, rng, quality):
    keys = [("full", 0, s) for s in SEEDS] + [
        (g, p, s) for g in GROUPS[1:] for p in range(N_PARTS) for s in SEEDS
    ]
    return {k: y * quality[k[0]] + rng.normal(size=len(y)) for k in keys}


def test_parts_are_separate_complete_and_stratified():
    y = pd.Series([1] * 40 + [0] * 362, index=[f"U{i}" for i in range(402)])
    parts = split_parts(y)
    assert len(parts) == N_PARTS
    assert sorted(np.concatenate(parts)) == sorted(y.index)  # everybody exactly once
    assert [int(y[p].sum()) for p in parts] == [10] * N_PARTS
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_group_means_match_scikit_learn():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.2).astype(int)
    scores = _scores(y, rng, dict.fromkeys(GROUPS, 1.0))
    result = compare(y, scores, share=0.2, n_resamples=5)
    for group in GROUPS:
        for metric, function in (("pr_auc", average_precision_score), ("roc_auc", roc_auc_score)):
            expected = np.mean([function(y, p) for k, p in scores.items() if k[0] == group])
            assert result["groups"][group][metric]["mean"] == pytest.approx(expected)


def test_a_clearly_better_group_is_found_and_equal_groups_are_not():
    rng = np.random.default_rng(1)
    y = (rng.random(3_000) < 0.2).astype(int)
    scores = _scores(y, rng, {"full": 2.0, "quarter": 1.0, "quarter_full_val": 1.0})
    differences = compare(y, scores, share=0.2, n_resamples=100)["differences"]
    better = differences["full - quarter"]["pr_auc"]
    equal = differences["quarter_full_val - quarter"]["pr_auc"]
    assert 0 < better["low"] < better["difference"] < better["high"]
    assert equal["low"] < 0 < equal["high"]


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [(0.001, 0.02, "more data helps"), (-0.02, -0.001, "more data hurts"),
     (-0.001, 0.02, "no difference shown"), (0.0, 0.02, "no difference shown")],
)
def test_verdict(low, high, expected):
    assert verdict(low, high) == expected


def test_run_saves_everything_and_refuses_a_second_time(tmp_path, monkeypatch):
    monkeypatch.setattr(full_scale, "_JOBS", 1)  # threads only get in the way on 800 rows
    monkeypatch.setitem(full_scale.XGB_PARAMS, "n_estimators", 5)
    _write_splits(tmp_path, {"train": 800, "val": 400, "test": 400}, np.random.default_rng(2))
    models_dir = tmp_path / "models"

    result = run(tmp_path, models_dir, SEEDS, n_resamples=5)

    names = {p.name for p in models_dir.iterdir()}
    assert {f"{full_scale.NAME}_seed{s}.json" for s in SEEDS} <= names
    assert json.loads((models_dir / f"{full_scale.NAME}_results.json").read_text()) == result
    assert result["users"] == {"train": 800, "val": 400, "test": 400}
    assert len(result["models"]) == len(SEEDS) * (1 + 2 * N_PARTS)
    predictions = pd.read_parquet(models_dir / f"{full_scale.NAME}_predictions.parquet")
    assert predictions.shape == (400, 2 + len(SEEDS) * (1 + 2 * N_PARTS))
    with pytest.raises(FileExistsError, match="scored once"):
        run(tmp_path, models_dir)
