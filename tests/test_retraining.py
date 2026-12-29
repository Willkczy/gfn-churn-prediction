"""The retraining comparison: same users for both models, scored once, decided by the fixed rule."""

import json

import numpy as np
import pandas as pd
import pytest

from src.dataset import pipeline as dataset_pipeline
from src.models import comparison, retraining
from src.models.comparison_config import V2_1
from src.models.retraining import compare, replace_old_model, run
from src.windows import Windows
from tests.test_comparison import _make_population

LATER = Windows(obs_start_week=7)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """600 users in two windows, two weeks apart, and the old models trained on the first one."""
    root = tmp_path_factory.mktemp("retraining")
    _, standard = _make_population(root / "standard", seed=1)
    raw, shifted = _make_population(root / "shifted", seed=2, windows=LATER, split_from=standard)
    paths = {"models_dir": root / "models", "frozen_path": root / "frozen.json"}
    comparison.train(standard, seeds=retraining.COMPARISON_SEEDS, **paths)
    result = run(shifted, standard, n_resamples=50, **paths)
    return {"standard": standard, "raw": raw, "shifted": shifted, "paths": paths, "result": result}


def test_both_models_score_the_test_users_of_the_standard_split(world):
    saved = pd.read_parquet(world["paths"]["models_dir"] / f"{retraining.NAME}_predictions.parquet")
    expected = dataset_pipeline.load_split_ids(world["standard"])["test"]
    assert set(saved["user_id"]) == set(expected)
    for age in ("old", "new"):
        columns = [f"{age}_seed{s}" for s in retraining.COMPARISON_SEEDS]
        assert saved[columns].notna().all(axis=None)
    assert set(world["result"]["groups"]) == set(retraining.GROUPS)


def test_results_can_be_read_back(world):
    path = world["paths"]["models_dir"] / f"{retraining.NAME}_results.json"
    assert json.loads(path.read_text()) == json.loads(json.dumps(world["result"]))


def test_the_version_label_belongs_to_the_acceptance_text(world):
    """Both describe v2.1, also after the code has moved on to another data version."""
    label = (V2_1.data_version, V2_1.data_acceptance)
    assert (retraining.DATA_VERSION, retraining.DATA_ACCEPTANCE) == label
    assert (world["result"]["data_version"], world["result"]["data_acceptance"]) == label


def test_a_second_run_is_refused(world):
    with pytest.raises(FileExistsError, match="scored once"):
        run(world["shifted"], world["standard"], **world["paths"])


def test_a_fresh_split_is_refused(world, tmp_path):
    """With new splits, the old model would meet users it was trained on."""
    for name in ("weekly_features.parquet",):
        (tmp_path / name).write_bytes((world["shifted"] / name).read_bytes())
    dataset_pipeline.run(world["raw"], tmp_path, LATER)
    with pytest.raises(ValueError, match="--split-from"):
        retraining.require_same_split(tmp_path, world["standard"])


def _copy_dataset(source, target):
    for path in source.iterdir():
        (target / path.name).write_bytes(path.read_bytes())
    return target


@pytest.mark.parametrize("keep_size", [True, False])
def test_a_training_user_in_the_scored_file_is_refused(world, tmp_path, keep_size):
    """The LSTM files beside it stay correct, but the models are scored on this one."""
    folder = _copy_dataset(world["shifted"], tmp_path)
    train, test = (pd.read_parquet(folder / f"xgboost_{s}.parquet") for s in ("train", "test"))
    pd.concat([train.iloc[:1], test.iloc[int(keep_size):]]).to_parquet(
        folder / "xgboost_test.parquet"
    )
    with pytest.raises(ValueError, match="test: not the users"):
        retraining.require_same_split(folder, world["standard"])


def test_a_user_in_two_splits_of_both_datasets_is_refused(world, tmp_path):
    folder = _copy_dataset(world["standard"], tmp_path)
    train, test = (pd.read_parquet(folder / f"xgboost_{s}.parquet") for s in ("train", "test"))
    pd.concat([train.iloc[:1], test]).to_parquet(folder / "xgboost_test.parquet")
    with pytest.raises(ValueError, match="appears twice"):
        retraining.require_same_split(folder, folder)


def test_the_standard_window_is_not_accepted_as_the_new_one(world):
    """It would be scored and labeled as weeks 7-10."""
    retraining.require_later_window(world["shifted"], world["standard"])
    for processed, standard in (("standard", "standard"), ("standard", "shifted")):
        with pytest.raises(ValueError, match="two weeks later"):
            retraining.require_later_window(world[processed], world[standard])


def test_an_old_model_that_was_changed_is_refused(world, tmp_path):
    source = world["paths"]["models_dir"]
    for seed in retraining.COMPARISON_SEEDS:
        name = f"{retraining.OLD_PREFIX}_xgb_seed{seed}.json"
        (tmp_path / name).write_bytes((source / name).read_bytes())
    retraining.load_old_models(tmp_path, world["paths"]["frozen_path"])
    with open(tmp_path / f"{retraining.OLD_PREFIX}_xgb_seed0.json", "a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="not the frozen model"):
        retraining.load_old_models(tmp_path, world["paths"]["frozen_path"])


def test_recent_sessions_counts_the_last_two_weeks_only(tmp_path):
    pd.DataFrame(
        {
            "user_id": ["gone"] * 4 + ["plays"] * 4,
            "week_num": [1, 2, 3, 4] * 2,
            "weekly_session_count": [9, 9, 0, 0, 0, 0, 1, 2],
        }
    ).to_parquet(tmp_path / "weekly_features.parquet")
    assert retraining.recent_sessions(tmp_path).to_dict() == {"gone": 0, "plays": 3}


def _scores(old_noise, new_noise, n=1_500):
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.15).astype(int)
    noise = {"old": old_noise, "new": new_noise, "rule": 5.0}
    return y, {k: y + rng.normal(size=(5 if k != "rule" else 1, n)) * s for k, s in noise.items()}


@pytest.mark.parametrize(
    "old_noise, new_noise, expected",
    [(2.0, 0.5, "better"), (0.5, 2.0, "worse"), (1.0, 1.0, "no difference shown")],
)
def test_verdict(old_noise, new_noise, expected):
    y, scores = _scores(old_noise, new_noise)
    assert compare(y, scores, share=0.15, n_resamples=100)["verdict"] == expected


def test_a_model_compared_with_itself_differs_only_by_seed():
    y, scores = _scores(1.0, 1.0)
    result = compare(y, {**scores, "new": scores["old"]}, share=0.15, n_resamples=100)
    difference = result["new - old"]["pr_auc"]
    assert difference["difference"] == 0
    assert difference["low"] < 0 < difference["high"]


@pytest.mark.parametrize(
    "still_playing, everybody, replace",
    [
        ("better", "better", True), ("better", "no difference shown", True),
        ("better", "worse", False), ("no difference shown", "better", False),
        ("worse", "better", False),
    ],
)
def test_the_rule_for_replacing_the_old_model(still_playing, everybody, replace):
    assert replace_old_model({"still_playing": still_playing, "all": everybody}) == replace
