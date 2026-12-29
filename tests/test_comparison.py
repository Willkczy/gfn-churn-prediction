"""The comparison on a tiny artificial population, from the dataset files to the recommendation."""

import dataclasses
import functools
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.dataset import pipeline as dataset_pipeline
from src.dataset.aggregation import STATIC_COLS
from src.evaluation import comparison_report
from src.models import comparison
from src.models.comparison import WEEKLY_COLS, calibrate, fit_calibration, weekly_table
from src.models.comparison_config import CANDIDATES, MODELS, V2_1, V3
from src.paths import REPO_ROOT
from src.windows import DEFAULT_WINDOWS

SEEDS = (42, 0)
NEW = 1001
HOLDOUTS = (501, 502)  # made-up generator seeds of the v3 populations in these tests
# Smaller than the real ones, to train faster.
SMALL_V2_1 = dataclasses.replace(V2_1, seeds=SEEDS, holdout_seeds=(NEW,))


@pytest.fixture
def no_training(monkeypatch):
    """For tests that call `train` with the real folders: if nothing refuses, they fail here and
    neither read the real data nor train."""
    def refuse(*args, **kwargs):
        pytest.fail("a test started a real training run")
    for name in ("load_inputs", "_train_models"):
        monkeypatch.setattr(comparison, name, refuse)


def _weekly_features(user_ids, risk, rng):
    rows = pd.DataFrame(
        {
            "user_id": np.repeat(user_ids, 4),
            "week_num": np.tile([1, 2, 3, 4], len(user_ids)),
        }
    )
    for column in WEEKLY_COLS:
        rows[column] = rng.normal(size=len(rows)) + np.repeat(risk, 4) * rows["week_num"] / 2
    for column in STATIC_COLS:
        rows[column] = np.repeat(rng.normal(size=len(user_ids)), 4)
    rows.loc[rows["week_num"] == 1, "playtime_wow_change"] = np.nan
    return rows


def _make_population(folder, seed, n=600, windows=DEFAULT_WINDOWS, split_from=None):
    """Raw and processed files, built by the real dataset pipeline.

    With `split_from`, `windows` start two weeks later than in that dataset: the users keep their
    split, and the first two weeks have the sessions of its last two.
    """
    rng = np.random.default_rng(seed)
    user_ids = np.array([f"U{i:06d}" for i in range(n)])
    churns = rng.random(n) < 0.3
    raw, processed = folder / "raw", folder / "processed"
    raw.mkdir(parents=True)
    processed.mkdir()
    persona = np.where(churns | (rng.random(n) < 0.1), "about_to_churn", "regular")
    pd.DataFrame({"user_id": user_ids, "persona": persona}).to_parquet(raw / "users.parquet")
    early = pd.DataFrame({"user_id": user_ids, "start_time": pd.Timestamp("2024-01-10")})
    # Spread over the prediction window, which must have sessions on every day.
    days = pd.date_range(windows.obs_end, windows.pred_end, inclusive="left")
    stay = user_ids[~churns]
    late = pd.DataFrame({"user_id": stay, "start_time": np.resize(days, len(stay))})
    weekly = _weekly_features(user_ids, churns.astype(float), rng)
    if split_from is not None:
        before = pd.read_parquet(split_from / "weekly_features.parquet")
        counts = before.loc[before["week_num"] > 2, "weekly_session_count"].to_numpy()
        weekly.loc[weekly["week_num"] <= 2, "weekly_session_count"] = counts
    weekly.to_parquet(processed / "weekly_features.parquet")
    # The pipeline compares the number of sessions in the features and in the raw data.
    n_obs = int(weekly["weekly_session_count"].sum())
    # Every user plays in the last two weeks before the cutoff, because only those are predicted.
    assert n_obs >= n
    last_week = pd.Timestamp(windows.obs_end) - pd.Timedelta(weeks=1)
    obs = pd.DataFrame({"user_id": np.resize(user_ids, n_obs), "start_time": last_week})
    pd.concat([early, obs, late]).to_parquet(raw / "session_logs.parquet")
    dataset_pipeline.run(raw, processed, windows, split_from)
    return raw, processed


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("comparison")
    raw, processed = _make_population(root / "old", seed=1)
    # The old test split must never be needed.
    for name in ("xgboost_test.parquet", "lstm_test.npz"):
        (processed / name).unlink()
    _make_population(root / "new" / f"seed_{NEW}", seed=2)
    paths = {
        "models_dir": root / "models", "frozen_path": root / "frozen.json", "setup": SMALL_V2_1
    }
    frozen = comparison.train(processed, **paths)
    comparison.score(root / "new", holdout_seeds=(NEW,), **paths)
    return root, raw, processed, paths, frozen


def _read(paths, which):
    path = comparison.predictions_path(paths["models_dir"], which)
    return pd.read_parquet(path).set_index("user_id")


def test_all_users_of_the_new_population_get_a_score_from_every_model(trained):
    root, _, _, paths, _ = trained
    predictions = _read(paths, NEW)
    raw = root / "new" / f"seed_{NEW}" / "raw"
    sessions = pd.read_parquet(raw / "session_logs.parquet")
    active = set(sessions.loc[sessions["start_time"] >= "2024-02-26", "user_id"])

    assert set(predictions.columns) == {"y_true"} | {
        f"{name}_seed{seed}" for name in MODELS for seed in SEEDS
    }
    assert len(predictions) == 600 and predictions.notna().all(axis=None)
    assert predictions["y_true"].tolist() == [int(u not in active) for u in predictions.index]


def test_saved_models_give_the_same_scores_as_right_after_training(trained):
    root, _, processed, paths, frozen = trained
    before = _read(paths, "val")

    # Score val again, this time with the models read from disk.
    scaler = comparison.joblib.load(comparison.scaler_path(paths["models_dir"]))
    val, _ = comparison.load_inputs(processed, ("val",), scaler)
    for name in comparison.MODEL_SUFFIX:
        path = comparison.model_path(paths["models_dir"], name, 42)
        model = comparison._load_model(name, path, scaler.n_features_in_)
        after = comparison.predict(name, model, val)
        np.testing.assert_allclose(after, before[f"{name}_seed42"], rtol=1e-6)

    w = frozen["models"]["ensemble"]["42"]["w"]
    np.testing.assert_allclose(
        before["ensemble_seed42"], w * before["xgb_seed42"] + (1 - w) * before["lstm_seed42"]
    )


def test_logistic_regression_does_not_depend_on_the_seed(trained):
    predictions = _read(trained[3], NEW)

    np.testing.assert_array_equal(predictions["logreg_seed42"], predictions["logreg_seed0"])


def test_training_and_scoring_run_only_once(trained):
    root, _, processed, paths, _ = trained

    with pytest.raises(FileExistsError, match="Already trained"):
        comparison.train(processed, **paths)
    with pytest.raises(FileExistsError, match="Already scored"):
        comparison.score(root / "new", holdout_seeds=(NEW,), **paths)


def test_the_saved_comparison_is_not_trained_again(no_training):
    """Its frozen choices are in git, so without options `train` stops in every clone."""
    with pytest.raises(FileExistsError, match="Already trained"):
        comparison.main(["train"])


def test_a_repeated_run_writes_only_to_its_own_folder(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(comparison, "train", lambda **kw: calls.update(train=kw) or {"models": {}})
    monkeypatch.setattr(comparison, "score", lambda **kw: calls.update(score=kw))
    monkeypatch.setattr(comparison_report, "report", lambda **kw: calls.update(report=kw))
    monkeypatch.setattr(comparison_report, "print_report", lambda results: None)
    for main, step in ((comparison.main, ["train"]), (comparison.main, ["score"]),
                       (comparison_report.main, [])):
        main([*step, "--output-dir", str(tmp_path)])

    for call in calls.values():
        assert call["setup"] == V2_1
        assert call["models_dir"] == tmp_path
        assert call["frozen_path"] == tmp_path / "model_comparison_frozen.json"
    assert calls["report"]["results_path"] == tmp_path / "comparison_v2_1_results.json"


def test_a_model_changed_after_freezing_is_refused(trained, tmp_path):
    _, _, _, paths, frozen = trained
    changed = {**frozen, "sha256": {**frozen["sha256"]}}
    name = next(iter(changed["sha256"]))
    changed["sha256"][name] = "0" * 64
    (tmp_path / "frozen.json").write_text(json.dumps(changed))

    with pytest.raises(ValueError, match=name):
        comparison.load_frozen(tmp_path / "frozen.json", paths["models_dir"], SMALL_V2_1)


def test_report_recommends_a_candidate_and_repeats_exactly(trained):
    root, raw, processed, paths, _ = trained

    def run():
        return comparison_report.report(
            root / "new", **paths, results_path=root / "results.json", train_raw_dir=raw,
            processed_dir=processed, holdout_seeds=(NEW,), n_resamples=60,
        )

    result = run()
    population = result["populations"][str(NEW)]
    best, scores = population["best"], population["scores"]

    assert population["recommended"] in CANDIDATES
    assert scores[best]["pr_auc"]["mean"] == max(scores[m]["pr_auc"]["mean"] for m in CANDIDATES)
    assert set(population["best_minus"]) == set(MODELS) - {best}
    assert population["group"]["users"] > 0
    assert run() == result
    assert json.loads((root / "results.json").read_text())["populations"].keys() == {str(NEW)}


def test_two_formats_with_different_users_are_rejected(trained, tmp_path):
    processed = trained[2]
    for name in ("weekly_features.parquet", "lstm_val.npz"):
        (tmp_path / name).write_bytes((processed / name).read_bytes())
    pd.read_parquet(processed / "xgboost_val.parquet").iloc[1:].to_parquet(
        tmp_path / "xgboost_val.parquet"
    )

    with pytest.raises(ValueError, match="same users"):
        comparison.load_inputs(tmp_path, ("val",))


def test_the_scaler_is_never_fitted_on_several_splits(trained):
    with pytest.raises(ValueError, match="train split alone"):
        comparison.load_inputs(trained[2], ("train", "val"))


def test_weekly_table_has_one_column_per_feature_and_week():
    rng = np.random.default_rng(0)
    weekly = _weekly_features(np.array(["a", "b", "c"]), np.zeros(3), rng)
    shuffled = weekly.sample(frac=1, random_state=0)

    table = weekly_table(shuffled, pd.Index(["c", "a"]))

    assert table.index.tolist() == ["c", "a"]
    assert table.shape == (2, 28 * 4 + 10)
    cell = weekly.query("user_id == 'c' and week_num == 2")
    assert table.loc["c", "avg_latency_w6"] == cell["avg_latency"].item()
    assert table.loc["c", "days_since_signup"] == cell["days_since_signup"].item()
    assert table["playtime_wow_change_w5"].isna().all()  # missing stays missing


def test_weekly_table_rejects_unknown_columns():
    weekly = _weekly_features(np.array(["a"]), np.zeros(1), np.random.default_rng(0))

    with pytest.raises(ValueError, match="persona"):
        weekly_table(weekly.assign(persona="casual"), pd.Index(["a"]))


def test_calibration_recovers_probabilities_and_keeps_the_ranking():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.01, 0.6, 50_000)
    y = (rng.random(50_000) < true_p).astype(int)
    odds = 6.3 * true_p / (1 - true_p)  # what weighting churners 6.3 times does to the score
    inflated = odds / (1 + odds)

    result = calibrate(inflated, fit_calibration(y, inflated))

    assert np.abs(result - true_p).max() < 0.02
    np.testing.assert_array_equal(np.argsort(result), np.argsort(inflated))


@pytest.mark.parametrize(
    ("a", "b", "linked"),
    [
        ("ensemble", "xgb", True),
        ("lstm", "ensemble", True),
        ("ensemble", "xgb_weekly", False),
        ("lstm", "xgb", False),
    ],
)
def test_only_the_ensemble_and_its_parts_share_seeds(a, b, linked):
    assert comparison_report.share_seeds(a, b) is linked


# ---------------------------------------------------------------------------
# v2.1 keeps its own settings
# ---------------------------------------------------------------------------

def test_v2_1_settings_are_the_ones_of_the_saved_comparison():
    saved = json.loads(V2_1.frozen_path.read_text())
    assert V2_1.frozen_path == REPO_ROOT / "docs" / "model_comparison_frozen.json"
    assert (V2_1.data_version, V2_1.data_acceptance) == (
        saved["data_version"], saved["data_acceptance"]
    )
    assert list(V2_1.seeds) == saved["seeds"] == [42, 0, 1, 2, 3]
    assert {name.startswith(f"{V2_1.prefix}_") for name in saved["sha256"]} == {True}
    assert V2_1.holdout_seeds == (1001, 1002)


def test_v3_settings():
    assert V3.seeds == (42, *range(19))
    assert len(set(V3.seeds)) == 20
    assert V3.prefix == "comparison_v3"
    assert V3.frozen_path == REPO_ROOT / "docs" / "model_comparison_v3_frozen.json"
    assert V3.data_version == "v3"
    assert "waived" not in V3.data_acceptance
    assert V3.holdout_seeds is None


def test_v2_1_carries_its_own_labels(trained, monkeypatch):
    """`DATA_VERSION` in src/models/config.py is v3 now."""
    root, raw, processed, paths, frozen = trained
    labels = {"data_version": V2_1.data_version, "data_acceptance": V2_1.data_acceptance}
    assert labels.items() <= frozen.items()

    results_path = root / "labels.json"
    results = comparison_report.report(
        root / "new", **paths, results_path=results_path, train_raw_dir=raw,
        processed_dir=processed, holdout_seeds=(NEW,), n_resamples=5,
    )
    assert labels.items() <= results.items()
    assert not {"auc_band", "separation"} & set(results)
    assert "reference_fewest_sessions" not in results["populations"][str(NEW)]

    logged = []
    monkeypatch.setattr(comparison_report, "log_run", lambda **run: logged.append(run))
    comparison_report.log(**paths, results_path=results_path)
    assert len(logged) == len(MODELS) * len(SEEDS) + 1
    assert all(labels.items() <= run["tags"].items() for run in logged)


# ---------------------------------------------------------------------------
# v3, from the command line
# ---------------------------------------------------------------------------

def _make_v3_build(folder, seed, n=400, n_inactive=60, delete_test=False):
    """Like a v3 build: the raw sessions are the ones the weekly features count, and `n_inactive`
    users have none in weeks 7-8, so they are in no split."""
    rng = np.random.default_rng(seed)
    user_ids = np.array([f"U{i:06d}" for i in range(n)])
    churns = rng.random(n) < 0.3
    raw, processed = folder / "raw", folder / "processed"
    raw.mkdir(parents=True)
    processed.mkdir()
    persona = np.where(churns | (rng.random(n) < 0.1), "about_to_churn", "regular")
    pd.DataFrame({"user_id": user_ids, "persona": persona}).to_parquet(raw / "users.parquet")

    weekly = _weekly_features(user_ids, churns.astype(float), rng)
    fading = np.repeat(churns, 4) & (weekly["week_num"] > 2)
    counts = 1 + rng.poisson(np.where(fading, 1, 4))
    inactive = weekly["user_id"].isin(user_ids[:n_inactive]) & (weekly["week_num"] > 2)
    weekly["weekly_session_count"] = np.where(inactive, 0, counts)
    weekly.to_parquet(processed / "weekly_features.parquet")

    week = weekly.loc[weekly.index.repeat(weekly["weekly_session_count"])]
    observed = pd.DataFrame({
        "user_id": week["user_id"],
        "start_time": pd.Timestamp("2024-01-29") + pd.to_timedelta(
            7 * (week["week_num"] - 1) + rng.uniform(0, 7, len(week)), "D"),
    })
    early = pd.DataFrame({"user_id": user_ids, "start_time": pd.Timestamp("2024-01-10")})
    stay = user_ids[~churns]
    days = pd.date_range("2024-02-26", "2024-03-11", inclusive="left")
    late = pd.DataFrame({"user_id": stay, "start_time": np.resize(days, len(stay))})
    pd.concat([early, observed, late]).to_parquet(raw / "session_logs.parquet")
    dataset_pipeline.run(raw, processed)
    if delete_test:
        for name in ("xgboost_test.parquet", "lstm_test.npz"):
            (processed / name).unlink()


@pytest.fixture(scope="module")
def v3(tmp_path_factory):
    """Trained, scored and reported with the three commands and all 20 seeds.

    The test files of the build do not exist. Only the number of resamples is smaller than in a real run.
    """
    root = tmp_path_factory.mktemp("v3")
    _make_v3_build(root / "build", seed=1, delete_test=True)
    for i, seed in enumerate(HOLDOUTS):
        _make_v3_build(root / "new" / f"seed_{seed}", seed=2 + i, n_inactive=50 + i)
    out = root / "out"
    comparison.main(["train", *_v3_options(root, "data")])
    comparison.main(["score", *_v3_options(root, "holdout")])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(comparison_report, "report",
                      functools.partial(comparison_report.report, n_resamples=60))
        comparison_report.main(_v3_options(root, "data", "holdout"))
    frozen = json.loads((out / "model_comparison_v3_frozen.json").read_text())
    results = json.loads((out / "comparison_v3_results.json").read_text())
    return root, frozen, results


def _v3_options(root, *data, holdouts=HOLDOUTS):
    options = ["--comparison", "v3", "--output-dir", str(root / "out")]
    if "data" in data:
        options += ["--data-dir", str(root / "build")]
    if "holdout" in data:
        options += ["--holdout-dir", str(root / "new"), "--holdout-seeds", *map(str, holdouts)]
    return options


def test_v3_trains_20_seeds_without_the_test_files(v3):
    root, frozen, _ = v3
    assert not list((root / "build" / "processed").glob("*test*"))
    assert frozen["seeds"] == list(V3.seeds)
    assert (frozen["data_version"], frozen["data_acceptance"]) == ("v3", V3.data_acceptance)
    assert "measured at scoring" in frozen["data_acceptance"]
    train = pd.read_parquet(root / "build" / "processed" / "xgboost_train.parquet")
    assert frozen["train_users"] == len(train) < 0.7 * 400
    assert frozen["train_churn_rate"] == train["churn"].mean()
    # Four trained models per seed and one scaler, all under the prefix of v3.
    assert len(frozen["sha256"]) == 4 * 20 + 1
    assert {name.startswith("comparison_v3_") for name in frozen["sha256"]} == {True}


def test_v3_scores_the_predicted_users_of_each_population(v3):
    root, _, results = v3
    for i, seed in enumerate(HOLDOUTS):
        saved = pd.read_parquet(root / "out" / f"comparison_v3_predictions_{seed}.parquet")
        assert len(saved) == results["populations"][str(seed)]["n_users"] == 400 - (50 + i)
        assert set(saved) == {"user_id", "y_true"} | {f"{m}_seed{s}" for m in MODELS for s in V3.seeds}


def test_v3_results_hold_the_verdicts(v3):
    _, _, results = v3
    populations = results["populations"]
    assert list(populations) == [str(s) for s in HOLDOUTS]
    assert (results["margin"], results["data_version"]) == (0.01, "v3")

    band = results["auc_band"]
    for p, r in populations.items():
        per_seed = r["scores"]["xgb"]["roc_auc"]["per_seed"]
        assert len(per_seed) == 20
        assert band["roc_auc"][p] == pytest.approx(np.mean(per_seed))
        assert r["recommended"] in CANDIDATES
        saved = results["separation"]["populations"][p]
        assert saved["range"] == r["differences"]["lstm - xgb_weekly"]["pr_auc"]["range"]
    inside = {p: 0.85 <= mean <= 0.93 for p, mean in band["roc_auc"].items()}
    assert (band["model"], band["inside"], band["met"]) == ("xgb", inside, all(inside.values()))
    word = "met" if band["met"] else "missed"
    assert results["data_acceptance"].startswith(f"AUC band 0.85-0.93 {word} ")
    assert "waived" not in json.dumps(results)


def test_v3_reference_without_a_model(v3):
    """Counted here from the weekly features, in the report from the raw sessions."""
    root, _, results = v3
    for seed in HOLDOUTS:
        r = results["populations"][str(seed)]
        reference = r["reference_fewest_sessions"]
        weekly = pd.read_parquet(root / "new" / f"seed_{seed}" / "processed/weekly_features.parquet")
        recent = weekly[weekly["week_num"] >= 3].groupby("user_id")["weekly_session_count"].sum()
        saved = pd.read_parquet(root / "out" / f"comparison_v3_predictions_{seed}.parquet")
        y, score = saved["y_true"], -recent.loc[saved["user_id"]].to_numpy()
        assert reference["roc_auc"]["value"] == pytest.approx(roc_auc_score(y, score))
        assert reference["pr_auc"]["value"] == pytest.approx(average_precision_score(y, score))
        low, high = reference["roc_auc"]["range_users_only"]
        assert low < reference["roc_auc"]["value"] < high
        assert set(reference) == {"pr_auc", "roc_auc", "recall_at_share", "group_roc_auc"}
        assert set(r["scores"]) == set(MODELS)  # so the rule never sees the reference


def test_the_reference_has_no_effect_on_anything_else(v3, tmp_path, monkeypatch):
    """The same report with a reference that is always right."""
    root, _, results = v3
    perfect = dict.fromkeys(("pr_auc", "roc_auc", "recall_at_share", "group_roc_auc"),
                            {"value": 1.0, "range_users_only": (1.0, 1.0)})
    monkeypatch.setattr(comparison_report, "score_fewest_sessions", lambda *args: perfect)
    paths = comparison.output_paths(root / "out", V3)
    changed = comparison_report.report(
        root / "new", **paths, results_path=tmp_path / "results.json", holdout_seeds=HOLDOUTS,
        train_raw_dir=root / "build" / "raw", processed_dir=root / "build" / "processed",
        n_resamples=60, setup=V3,
    )
    changed = json.loads(json.dumps(changed))
    results = json.loads(json.dumps(results))  # a copy
    for seed in map(str, HOLDOUTS):
        assert changed["populations"][seed].pop("reference_fewest_sessions")["pr_auc"]["value"] == 1
        assert results["populations"][seed].pop("reference_fewest_sessions")["pr_auc"]["value"] < 1
    assert changed == results


def test_v3_is_trained_and_scored_only_once(v3):
    root = v3[0]
    def files():
        return {p.name: p.stat().st_mtime_ns for p in (root / "out").iterdir()}
    before = files()

    with pytest.raises(FileExistsError, match="Already trained"):
        comparison.main(["train", *_v3_options(root, "data")])
    # Neither the same populations again nor others.
    for holdouts in (HOLDOUTS, HOLDOUTS[::-1], (501, 503), (503, 504)):
        with pytest.raises(FileExistsError, match="Already scored"):
            comparison.main(["score", *_v3_options(root, "holdout", holdouts=holdouts)])
    assert files() == before


@pytest.mark.parametrize("left", ["comparison_v3_xgb_seed18.json", "model_comparison_v3_frozen.json"])
def test_v3_is_not_trained_again_if_only_one_part_is_left(v3, tmp_path, no_training, left):
    """A clone has the frozen file but no models; the frozen file alone can be lost too."""
    (tmp_path / left).write_bytes((v3[0] / "out" / left).read_bytes())
    with pytest.raises(FileExistsError, match="Already trained"):
        comparison.main(["train", "--comparison", "v3", "--data-dir", str(v3[0] / "build"),
                         "--output-dir", str(tmp_path)])
    assert [p.name for p in tmp_path.iterdir()] == [left]


@pytest.mark.parametrize("holdouts", [(7, 501), (501, 42), (1001, 501), (501, 1002), (1001, 1002)])
def test_v3_refuses_used_generator_seeds(v3, holdouts):
    root = v3[0]
    with pytest.raises(ValueError, match="already used"):
        comparison.main(["score", *_v3_options(root, "holdout", holdouts=holdouts)])
    with pytest.raises(ValueError, match="already used"):
        comparison_report.main(_v3_options(root, "data", "holdout", holdouts=holdouts))


@pytest.mark.parametrize("holdouts", [(501,), (501, 501), (501, 502, 503)])
def test_v3_needs_two_different_populations(v3, holdouts):
    with pytest.raises(ValueError, match="2 different populations"):
        comparison.main(["score", *_v3_options(v3[0], "holdout", holdouts=holdouts)])


def _copy_of_trained(v3, folder):
    """The models of `v3`, not scored yet."""
    folder.mkdir()
    for path in (v3[0] / "out").iterdir():
        if not any(part in path.name for part in ("predictions_5", "results", "scored")):
            (folder / path.name).write_bytes(path.read_bytes())
    return folder


def test_a_broken_second_population_does_not_use_up_the_first(v3, tmp_path):
    out = _copy_of_trained(v3, tmp_path / "out")
    new = tmp_path / "new"
    new.mkdir()
    (new / "seed_501").symlink_to(v3[0] / "new" / "seed_501")
    with pytest.raises(FileNotFoundError):
        comparison.main(["score", "--comparison", "v3", "--output-dir", str(out),
                         "--holdout-dir", str(new), "--holdout-seeds", "501", "502"])
    assert not list(out.glob("*predictions_5*"))


def _unscored_run(v3, folder, **changes):
    """A run folder with the trained models of `v3`, and `changes` in its frozen file."""
    _copy_of_trained(v3, folder / "out")
    path = folder / "out" / V3.frozen_path.name
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))
    return folder


def _score(run, *populations):
    """`score` on the command line, with these folders as populations 501 and 502."""
    for seed, folder in zip(HOLDOUTS, populations):
        (run / "new").mkdir(exist_ok=True)
        (run / "new" / f"seed_{seed}").symlink_to(folder)
    comparison.main(["score", *_v3_options(run, "holdout")])


def _nothing_was_scored(run):
    return not list((run / "out").glob("*predictions_5*"))


@pytest.fixture(scope="module")
def old_build(tmp_path_factory):
    """Built like v2.1: users without a session in weeks 7-8 are in the splits too."""
    folder = tmp_path_factory.mktemp("old") / "build"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dataset_pipeline, "predicted_users", lambda sessions, windows: sessions["user_id"])
        _make_v3_build(folder, seed=9)
    return folder


@pytest.fixture
def no_models_trained(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("models were trained on data that should be refused")
    monkeypatch.setattr(comparison, "_train_models", refuse)


def test_v3_is_not_trained_on_data_built_before_v3(old_build, tmp_path, no_models_trained):
    with pytest.raises(ValueError, match=r"not built as v3: \d+ users"):
        comparison.main(["train", "--comparison", "v3", "--data-dir", str(old_build),
                         "--output-dir", str(tmp_path / "out")])


def test_v3_does_not_score_a_population_built_before_v3(v3, old_build, tmp_path):
    run = _unscored_run(v3, tmp_path)
    with pytest.raises(ValueError, match="not built as v3: 60 users"):
        _score(run, v3[0] / "new" / "seed_501", old_build)
    assert _nothing_was_scored(run)


def test_v3_does_not_score_a_population_with_missing_users(v3, tmp_path):
    folder = tmp_path / "population"
    shutil.copytree(v3[0] / "new" / "seed_502", folder)
    processed = folder / "processed"
    test = pd.read_parquet(processed / "xgboost_test.parquet")
    test.iloc[1:].to_parquet(processed / "xgboost_test.parquet")
    with np.load(processed / "lstm_test.npz", allow_pickle=True) as npz:
        kept = npz["user_ids"] != test.index[0]
        arrays = {k: v if k == "feature_names" else v[kept] for k, v in npz.items()}
    np.savez(processed / "lstm_test.npz", **arrays)

    run = _unscored_run(v3, tmp_path)
    with pytest.raises(ValueError, match="1 users are missing"):
        _score(run, v3[0] / "new" / "seed_501", folder)
    assert _nothing_was_scored(run)


def test_a_v3_build_is_not_trained_as_v2_1(v3, tmp_path, no_models_trained):
    """Without `--comparison v3` it would get the label and the waiver of v2.1."""
    with pytest.raises(ValueError, match="is not v2.1-feature-fix.*Use --comparison v3"):
        comparison.main(["train", "--data-dir", str(v3[0] / "build"), "--output-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_a_v3_population_is_not_scored_as_v2_1(v3, trained, tmp_path):
    paths = trained[3]
    for path in paths["models_dir"].glob("*seed*"):
        shutil.copy(path, tmp_path)
    shutil.copy(comparison.scaler_path(paths["models_dir"]), tmp_path)
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / f"seed_{NEW}").symlink_to(v3[0] / "new" / "seed_501")
    with pytest.raises(ValueError, match="is not v2.1-feature-fix"):
        comparison.score(tmp_path / "new", **paths | {"models_dir": tmp_path})
    assert not list(tmp_path.glob("*predictions*"))


def test_the_training_data_is_not_a_new_population(v3, tmp_path):
    """The build under the name of a new generator seed, its test users included, in a copy."""
    build = tmp_path / "copy"
    _make_v3_build(build, seed=1)
    run = _unscored_run(v3, tmp_path)
    with pytest.raises(ValueError, match="same users and sessions as the training data"):
        _score(run, v3[0] / "new" / "seed_501", build)
    assert _nothing_was_scored(run)


def test_one_population_is_not_scored_twice_under_two_names(v3, tmp_path):
    run = _unscored_run(v3, tmp_path)
    same = v3[0] / "new" / "seed_501"
    with pytest.raises(ValueError, match="same users and sessions as population 501"):
        _score(run, same, same)
    assert _nothing_was_scored(run)


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"seeds": [42]}, "has the seeds"),
        ({"seeds": list(V3.seeds)[::-1]}, "has the seeds"),
        ({"sha256": {}}, "does not list exactly the model files"),
        ({"sha256": {"comparison_v3_xgb_seed42.json": ""}}, "does not list exactly the model files"),
    ],
)
def test_an_incomplete_frozen_file_is_refused(v3, tmp_path, changes, reason):
    run = _unscored_run(v3, tmp_path, **changes)
    with pytest.raises(ValueError, match=reason):
        _score(run, *(v3[0] / "new" / f"seed_{s}" for s in HOLDOUTS))
    assert _nothing_was_scored(run)

    for seed in HOLDOUTS:
        shutil.copy(v3[0] / "out" / f"comparison_v3_predictions_{seed}.parquet", run / "out")
    (run / "build").symlink_to(v3[0] / "build")
    with pytest.raises(ValueError, match=reason):
        comparison_report.main(_v3_options(run, "data", "holdout"))
    assert not (run / "out" / "comparison_v3_results.json").exists()


def test_the_report_needs_the_data_of_the_training(v3, tmp_path):
    """Another build, and one that only differs in users outside the train split."""
    out = tmp_path / "out"
    shutil.copytree(v3[0] / "out", out)
    (tmp_path / "new").symlink_to(v3[0] / "new")
    before = (out / "comparison_v3_results.json").read_bytes()

    (tmp_path / "build").symlink_to(v3[0] / "new" / "seed_501")
    with pytest.raises(ValueError, match="not the data that the frozen models were trained on"):
        comparison_report.main(_v3_options(tmp_path, "data", "holdout"))

    (tmp_path / "build").unlink()
    shutil.copytree(v3[0] / "build", tmp_path / "build")
    path = tmp_path / "build" / "processed" / "weekly_features.parquet"
    weekly = pd.read_parquet(path)
    weekly.loc[0, "weekly_session_count"] += 1
    weekly.to_parquet(path)
    with pytest.raises(ValueError, match="not the data that the frozen models were trained on"):
        comparison_report.main(_v3_options(tmp_path, "data", "holdout"))
    assert (out / "comparison_v3_results.json").read_bytes() == before


@pytest.mark.parametrize("wrong", ["501", "502", "training"])
def test_the_report_needs_the_raw_data_of_the_scored_users(v3, tmp_path, wrong):
    """All populations have the same user_ids, so nothing else would show it."""
    shutil.copytree(v3[0] / "out", tmp_path / "out")
    before = (tmp_path / "out" / "comparison_v3_results.json").read_bytes()
    folders = {"501": v3[0] / "new/seed_501", "502": v3[0] / "new/seed_502", "training": v3[0] / "build"}
    copies = {"501": "new/seed_501", "502": "new/seed_502", "training": "build"}
    for name, copy in copies.items():
        other = "502" if name == "501" else "501"
        (tmp_path / copy).mkdir(parents=True)
        (tmp_path / copy / "processed").symlink_to(folders[name] / "processed")
        (tmp_path / copy / "raw").symlink_to(folders[other if name == wrong else name] / "raw")

    with pytest.raises(ValueError, match=f"{copies[wrong]}/raw does not belong to these users"):
        comparison_report.main(_v3_options(tmp_path, "data", "holdout"))
    assert (tmp_path / "out" / "comparison_v3_results.json").read_bytes() == before


def test_the_v2_1_report_checks_the_raw_data_too(trained, tmp_path):
    root, raw, processed, paths, _ = trained
    (tmp_path / f"seed_{NEW}").mkdir()
    (tmp_path / f"seed_{NEW}" / "raw").symlink_to(raw)
    with pytest.raises(ValueError, match="does not belong to these users"):
        comparison_report.report(tmp_path, **paths, results_path=tmp_path / "results.json",
                                 train_raw_dir=raw, processed_dir=processed, n_resamples=5)
    assert not (tmp_path / "results.json").exists()


@pytest.mark.parametrize("seeds", [["1001"], ["501", "502"], ["1001", "1002", "501"]])
def test_v2_1_keeps_its_two_populations(tmp_path, seeds):
    """Otherwise its report replaces the saved results with those of other populations."""
    results = tmp_path / "comparison_v2_1_results.json"
    results.write_text("saved")
    options = ["--output-dir", str(tmp_path), "--holdout-seeds", *seeds]
    for main, step in ((comparison_report.main, []), (comparison.main, ["score"])):
        with pytest.raises(ValueError, match=r"populations of v2.1-feature-fix are \(1001, 1002\)"):
            main([*step, *options])
    assert results.read_text() == "saved"


# --- One run at a time, and a run that was interrupted ---

class Interrupted(BaseException):
    """Like Ctrl-C: not an error that the code could handle."""


# The steps of saving, by what they do to the disk and not by the functions of comparison.py
STEPS = {
    "rename": [(os, "replace"), (shutil, "move")],
    "write_text": [(Path, "write_text")],
    "dump": [(comparison.joblib, "dump")],
}


def _stop(patch, step, call, after=False):
    """The `call`-th time of `step` stops the run, before or after it has done its work."""
    calls = []

    def stopping(real):
        def stops(*args, **kwargs):
            calls.append(args)
            now = len(calls) == call
            if now and not after:
                raise Interrupted
            result = real(*args, **kwargs)
            if now:
                raise Interrupted
            return result
        return stops
    for owner, name in STEPS.get(step, [(comparison, step)]):
        patch.setattr(owner, name, stopping(getattr(owner, name)))


def _files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


SMALL_V3 = dataclasses.replace(V3, seeds=SEEDS)
N_TRAIN_FILES = 11  # 8 models, scaler, val scores, frozen file


@pytest.fixture(scope="module")
def small_run(v3, tmp_path_factory):
    """`train` with two seeds and without a stop: how to call it in another folder, and its files.

    The models are trained once; every later `train` gets them from here.
    """
    processed = v3[0] / "build" / "processed"
    train_set, scaler = comparison.load_inputs(processed, ("train",))
    val_set, _ = comparison.load_inputs(processed, ("val",), scaler)
    models, info = comparison._train_models(train_set, val_set, SEEDS)

    def train(folder):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(comparison, "_train_models",
                          lambda *args: (models, {k: dict(v) for k, v in info.items()}))
            comparison.train(processed, **comparison.output_paths(folder, SMALL_V3), setup=SMALL_V3)
    folder = tmp_path_factory.mktemp("small") / "out"
    train(folder)
    files = _files(folder)
    assert len(files) == N_TRAIN_FILES
    return train, files


@pytest.mark.parametrize(
    "step, call, after",
    [
        ("fit_calibration", 7, False),  # nothing saved yet
        ("_save_model", 1, False), ("_save_model", 3, True), ("dump", 3, True),
        ("_save_scores", 1, False), ("_save_scores", 1, True),
        ("write_text", 1, False), ("write_text", 1, True),
        *(("rename", call, False) for call in range(1, N_TRAIN_FILES + 1)),
        ("rename", N_TRAIN_FILES, True),
    ],
)
def test_train_can_stop_at_every_step(v3, small_run, tmp_path, monkeypatch, step, call, after):
    train, files = small_run
    out = tmp_path / "out"
    with monkeypatch.context() as patch:
        _stop(patch, step, call, after)
        with pytest.raises(Interrupted):
            train(out)

    complete = (step, call, after) == ("rename", N_TRAIN_FILES, True)
    if complete:  # nothing is left to do, and `score` works
        with pytest.raises(FileExistsError, match="Already trained"):
            train(out)
        comparison.score(v3[0] / "new", **comparison.output_paths(out, SMALL_V3),
                         holdout_seeds=HOLDOUTS, setup=SMALL_V3)
        assert files.items() <= _files(out).items()
        return
    with pytest.raises(FileNotFoundError, match="`train` has not finished"):
        comparison.score(v3[0] / "new", **comparison.output_paths(out, SMALL_V3),
                         holdout_seeds=HOLDOUTS, setup=SMALL_V3)
    train(out)
    assert _files(out) == files


@pytest.fixture(scope="module")
def other_populations(v3, tmp_path_factory):
    """Folders with the populations 501 and X, where X is not the population 502 of `v3`."""
    root = tmp_path_factory.mktemp("others")
    _make_v3_build(root / "third", seed=4, n_inactive=49)
    # The same users and sessions as 502, but one value of one feature is different.
    shutil.copytree(v3[0] / "new" / "seed_502", root / "changed")
    path = root / "changed" / "processed" / "xgboost_val.parquet"
    flat = pd.read_parquet(path)
    flat.iloc[0, flat.columns.get_loc("avg_fps")] += 0.001
    flat.to_parquet(path)
    folders = {}
    for name, seed, source in (("another seed", 503, "third"), ("other users", 502, "third"),
                               ("one other value", 502, "changed")):
        folder = root / name
        folder.mkdir()
        (folder / "seed_501").symlink_to(v3[0] / "new" / "seed_501")
        (folder / f"seed_{seed}").symlink_to(root / source)
        folders[name] = (folder, (501, seed))
    return folders


@pytest.mark.parametrize(
    "step, call, after, scored",
    [
        ("rename", 1, True, 0),  # the record of the populations is in place
        ("predict_all", 1, False, 0), ("_save_scores", 1, False, 0), ("_save_scores", 1, True, 0),
        ("rename", 2, False, 0), ("rename", 2, True, 1),
        ("predict_all", 2, False, 1), ("_save_scores", 2, False, 1), ("_save_scores", 2, True, 1),
        ("rename", 3, False, 1), ("rename", 3, True, 2),
    ],
)
def test_score_can_stop_at_every_step(
    v3, other_populations, tmp_path, monkeypatch, step, call, after, scored
):
    """Then only the same populations can be scored, and what is scored stays."""
    run = _unscored_run(v3, tmp_path)
    (run / "new").symlink_to(v3[0] / "new")
    (run / "build").symlink_to(v3[0] / "build")
    out = run / "out"
    with monkeypatch.context() as patch:
        _stop(patch, step, call, after)
        with pytest.raises(Interrupted):
            comparison.main(["score", *_v3_options(run, "holdout")])

    def state():
        return {name: ((out / name).stat().st_mtime_ns, data) for name, data in _files(out).items()}
    stopped = state()
    for folder, seeds in other_populations.values():
        options = ["score", "--comparison", "v3", "--output-dir", str(out), "--holdout-dir", str(folder)]
        with pytest.raises(FileExistsError, match="Scoring was started|Already scored"):
            comparison.main([*options, "--holdout-seeds", *map(str, seeds)])
    if scored < 2:
        with pytest.raises(FileNotFoundError, match="Not scored yet"):
            comparison_report.main(_v3_options(run, "data", "holdout"))
        with pytest.raises(FileExistsError, match="Already trained"):
            comparison.main(["train", *_v3_options(run, "data")])
    assert state() == stopped
    first = {n for n in stopped if n.startswith("comparison_v3_predictions_5")}
    assert len(first) == scored

    if scored == 2:
        with pytest.raises(FileExistsError, match="Already scored"):
            comparison.main(["score", *_v3_options(run, "holdout")])
    else:
        comparison.main(["score", *_v3_options(run, "holdout", holdouts=HOLDOUTS[::-1])])
    whole_run = {n: b for n, b in _files(v3[0] / "out").items() if n != "comparison_v3_results.json"}
    whole_run[V3.frozen_path.name] = (out / V3.frozen_path.name).read_bytes()  # only formatted differently
    assert _files(out) == whole_run
    assert {n: stopped[n] for n in first}.items() <= state().items()  # not scored again


@pytest.mark.parametrize("step, call, after", [("write_text", 1, False), ("write_text", 1, True), ("rename", 1, False)])
def test_score_can_stop_before_the_first_prediction(v3, tmp_path, monkeypatch, step, call, after):
    """The record is not in place and nothing is predicted: the attempt is not used up."""
    run = _unscored_run(v3, tmp_path)
    (run / "new").symlink_to(v3[0] / "new")
    before = _files(run / "out")
    with monkeypatch.context() as patch:
        _stop(patch, step, call, after)
        patch.setattr(comparison, "predict_all", lambda *args: pytest.fail("predicted without a record"))
        with pytest.raises(Interrupted):
            comparison.main(["score", *_v3_options(run, "holdout")])
    visible = {n: b for n, b in _files(run / "out").items() if not n.startswith(".")}
    assert visible == before

    comparison.main(["score", *_v3_options(run, "holdout")])
    whole_run = {n: b for n, b in _files(v3[0] / "out").items() if n != "comparison_v3_results.json"}
    assert _files(run / "out") == {**whole_run, V3.frozen_path.name: before[V3.frozen_path.name]}


@pytest.mark.parametrize("problem", ["path", "version", "copy of the build", "columns", "infinite"])
def test_a_refused_population_does_not_use_up_the_attempt(v3, old_build, tmp_path, problem):
    run = _unscored_run(v3, tmp_path)
    before = _files(run / "out")
    folder = tmp_path / "bad"
    if problem == "version":
        folder = old_build
    elif problem == "copy of the build":
        _make_v3_build(folder, seed=1)
    elif problem != "path":
        shutil.copytree(v3[0] / "new" / "seed_502", folder)
        path = folder / "processed" / "xgboost_test.parquet"
        flat = pd.read_parquet(path)
        if problem == "columns":
            flat = flat[[*flat.columns[1::-1], *flat.columns[2:]]]
            for split in ("train", "val"):
                other = path.with_name(f"xgboost_{split}.parquet")
                pd.read_parquet(other)[flat.columns].to_parquet(other)
        else:
            flat.iloc[0, 0] = np.inf
        flat.to_parquet(path)
    with pytest.raises((ValueError, FileNotFoundError)):
        _score(run, v3[0] / "new" / "seed_501", folder)
    assert _files(run / "out") == before

    (run / "new" / "seed_502").unlink()
    (run / "new" / "seed_502").symlink_to(v3[0] / "new" / "seed_502")
    comparison.main(["score", *_v3_options(run, "holdout")])
    assert not _nothing_was_scored(run)


def _store_differently(processed, how):
    path = processed / "weekly_features.parquet"
    weekly = pd.read_parquet(path)
    if how == "shuffled":
        weekly = weekly.sample(frac=1, random_state=0)[weekly.columns[::-1]]
    elif how == "categories":
        weekly["user_id"] = weekly["user_id"].astype("category")
    else:
        weekly = weekly.astype({"weekly_session_count": how, "week_num": how})
    weekly.to_parquet(path)


@pytest.mark.parametrize("how", ["float64", "float32", "int8", "Int64", "shuffled", "categories"])
def test_the_build_is_recognized_however_it_is_stored(v3, tmp_path, how):
    """As a new population it is refused, and for the report it is still the training data."""
    build = tmp_path / "build"
    _make_v3_build(build, seed=1)
    _store_differently(build / "processed", how)
    run = _unscored_run(v3, tmp_path)
    with pytest.raises(ValueError, match="same users and sessions as the training data"):
        _score(run, v3[0] / "new" / "seed_501", build)
    assert _nothing_was_scored(run)

    labels = pd.read_parquet(build / "processed" / "xgboost_train.parquet")["churn"]
    comparison.require_training_data(build / "processed", labels, v3[1])


def test_the_order_of_the_populations_changes_nothing(v3, tmp_path):
    """`--holdout-seeds 1002 1001` must not rewrite the saved results in another order."""
    assert comparison.check_holdout_seeds((1002, 1001)) == (1001, 1002)
    root = v3[0]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(comparison_report, "report",
                      functools.partial(comparison_report.report, n_resamples=60))
        shutil.copytree(root / "out", tmp_path / "out")
        (tmp_path / "new").symlink_to(root / "new")
        (tmp_path / "build").symlink_to(root / "build")
        comparison_report.main(_v3_options(tmp_path, "data", "holdout", holdouts=HOLDOUTS[::-1]))
    name = "comparison_v3_results.json"
    assert (tmp_path / "out" / name).read_bytes() == (root / "out" / name).read_bytes()


def test_the_v2_1_results_do_not_depend_on_the_order(trained, tmp_path):
    """The same for v2.1, with two populations scored by its models."""
    root, raw, processed, paths, _ = trained
    setup = dataclasses.replace(SMALL_V2_1, holdout_seeds=(1001, 1002))
    out = tmp_path / "out"
    out.mkdir()
    for path in paths["models_dir"].iterdir():
        if "predictions_1" not in path.name and "scored" not in path.name:
            shutil.copy(path, out)
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "seed_1001").symlink_to(root / "new" / f"seed_{NEW}")
    _make_population(tmp_path / "new" / "seed_1002", seed=3)
    options = {"models_dir": out, "frozen_path": paths["frozen_path"], "setup": setup}
    comparison.score(tmp_path / "new", **options)

    def results(seeds):
        comparison_report.report(tmp_path / "new", **options, holdout_seeds=seeds, train_raw_dir=raw,
                                 processed_dir=processed, n_resamples=5)
        return (out / "comparison_v2_1_results.json").read_bytes()
    assert results(None) == results((1002, 1001)) == results((1001, 1002))


def test_only_one_run_at_a_time(v3, tmp_path, monkeypatch):
    """A second `score` or `train` in the same folder, while the first one reads its models."""
    run = _unscored_run(v3, tmp_path)
    (run / "new").symlink_to(v3[0] / "new")
    (run / "build").symlink_to(v3[0] / "build")
    load, refused = comparison.joblib.load, []

    def load_and_start_another(path):
        if not refused:
            refused.append(True)
            with pytest.raises(RuntimeError, match="Another run"):
                comparison.main(["score", *_v3_options(run, "holdout")])
            (run / "out" / V3.frozen_path.name).rename(run / "frozen")
            files = [p.rename(run / p.name) for p in (run / "out").iterdir()]
            with pytest.raises(RuntimeError, match="Another run"):
                comparison.main(["train", *_v3_options(run, "data")])
            (run / "frozen").rename(run / "out" / V3.frozen_path.name)
            for p in files:
                p.rename(run / "out" / p.name)
        return load(path)
    monkeypatch.setattr(comparison.joblib, "load", load_and_start_another)
    comparison.main(["score", *_v3_options(run, "holdout")])
    assert refused and not _nothing_was_scored(run)


def test_a_killed_run_leaves_no_lock(v3, tmp_path):
    """Killed while the second population is saved, with no chance to clean up."""
    run = _unscored_run(v3, tmp_path)
    (run / "new").symlink_to(v3[0] / "new")
    options = _v3_options(run, "holdout")
    code = f"""
import os, signal
from src.models import comparison
save, calls = comparison._save_scores, []
def kill(*args):
    calls.append(1)
    if len(calls) == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    save(*args)
comparison._save_scores = kill
comparison.main(["score", *{options!r}])
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert done.returncode == -signal.SIGKILL, done.stderr.decode()
    assert [p.name for p in (run / "out").glob("*predictions_5*")] == ["comparison_v3_predictions_501.parquet"]
    comparison.main(["score", *options])
    assert len(list((run / "out").glob("*predictions_5*"))) == 2


def test_the_two_comparisons_do_not_mix(v3, trained):
    """The models of one with the settings of the other."""
    v3_frozen = v3[0] / "out" / "model_comparison_v3_frozen.json"
    with pytest.raises(ValueError, match="is for v3, not for v2.1"):
        comparison.read_frozen(v3_frozen)
    with pytest.raises(ValueError, match="is for v2.1-feature-fix, not for v3"):
        comparison.read_frozen(trained[3]["frozen_path"], V3)


@pytest.mark.parametrize(
    "main, options, missing",
    [
        (comparison.main, ["train"], "--data-dir"),
        (comparison.main, ["score"], "--holdout-dir, --holdout-seeds"),
        (comparison.main, ["score", "--holdout-dir", "x"], "--holdout-seeds"),
        (comparison_report.main, [], "--data-dir, --holdout-dir, --holdout-seeds"),
    ],
)
def test_v3_has_no_default_data(no_training, capsys, main, options, missing):
    """Nobody trains or scores by accident on what happens to be in data/ or scratch/."""
    with pytest.raises(SystemExit):
        main([*options, "--comparison", "v3"])
    assert f"needs {missing}\n" in capsys.readouterr().err


def test_v3_without_an_output_folder_uses_models_and_docs(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(comparison, "train", lambda **kw: calls.update(train=kw) or {"models": {}})
    monkeypatch.setattr(comparison, "score", lambda **kw: calls.update(score=kw))
    monkeypatch.setattr(comparison_report, "report", lambda **kw: calls.update(report=kw))
    monkeypatch.setattr(comparison_report, "print_report", lambda results: None)
    options = [o for o in _v3_options(tmp_path, "data", "holdout")
               if o not in ("--output-dir", str(tmp_path / "out"))]
    comparison.main(["train", *options])
    comparison.main(["score", *options])
    comparison_report.main(options)

    for call in calls.values():
        assert (call["setup"], call["models_dir"], call["frozen_path"]) == (
            V3, REPO_ROOT / "models", REPO_ROOT / "docs" / "model_comparison_v3_frozen.json"
        )
    assert calls["report"]["results_path"] == REPO_ROOT / "models" / "comparison_v3_results.json"
    assert calls["train"]["processed_dir"] == calls["report"]["processed_dir"]
    assert calls["report"]["processed_dir"] == tmp_path / "build" / "processed"
    assert calls["report"]["train_raw_dir"] == tmp_path / "build" / "raw"
    for step in ("score", "report"):
        assert calls[step]["holdout_dir"] == tmp_path / "new"
        assert tuple(calls[step]["holdout_seeds"]) == HOLDOUTS


def test_v3_results_are_logged_with_their_own_labels(v3, monkeypatch):
    logged = []
    monkeypatch.setattr(comparison_report, "log_run", lambda **run: logged.append(run))
    comparison_report.main(["--log", *_v3_options(v3[0])])
    assert len(logged) == len(MODELS) * 20 + 1
    results = v3[2]
    for run in logged:
        assert run["tags"]["data_version"] == "v3"
        assert run["tags"]["data_acceptance"] == results["data_acceptance"]
        assert all(path.is_file() for path in run["artifacts"])
    assert logged[-1]["model_name"] == "comparison_v3"
    assert logged[-1]["params"]["n_resamples"] == 60  # the number used, not the default
    assert logged[-1]["tags"]["auc_band_met"] == str(results["auc_band"]["met"])
    assert logged[-1]["tags"]["lstm_vs_xgb_weekly"] == results["separation"]["verdict"]


# ---------------------------------------------------------------------------
# The verdicts R2 and R4
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "first, second, inside",
    [
        (0.90, 0.91, (True, True)),
        (0.85, 0.93, (True, True)),  # the ends belong to the band
        (0.90, 0.9301, (True, False)),
        (0.8499, 0.90, (False, True)),
        (0.80, 0.95, (False, False)),  # the mean of the two does not count
    ],
)
def test_auc_band_is_met_only_in_both_populations(first, second, inside):
    verdict = comparison_report.auc_band_verdict({"501": first, "502": second})
    assert tuple(verdict["inside"].values()) == inside
    assert verdict["met"] is (inside == (True, True))


@pytest.mark.parametrize(
    "first, second, verdict, higher",
    [
        ((0.001, 0.02), (0.002, 0.03), "separated", "lstm"),
        ((-0.02, -0.001), (-0.03, -0.002), "separated", "xgb_weekly"),
        ((0.001, 0.02), (-0.001, 0.03), "not separated", None),
        ((-0.01, 0.02), (-0.02, 0.01), "not separated", None),
        ((0.001, 0.02), (-0.03, -0.002), "not separated", None),  # opposite sides
        ((0.0, 0.02), (0.002, 0.03), "not separated", None),  # 0 is in the range
    ],
)
def test_separated_only_on_the_same_side_in_both_populations(first, second, verdict, higher):
    differences = {p: {"mean": sum(r) / 2, "range": r} for p, r in (("501", first), ("502", second))}
    result = comparison_report.separation_verdict(differences)
    assert (result["verdict"], result["higher"]) == (verdict, higher)
    assert result["difference"] == "lstm - xgb_weekly"


@pytest.mark.parametrize("auc, met", [(0.90, True), (0.95, False)])
def test_results_say_whether_the_band_was_met(capsys, auc, met):
    """From the scores to the text, in both directions."""
    def population(recommended):
        score = {m: {"roc_auc": {"mean": auc if m == "xgb" else 0.5}} for m in MODELS}
        return {
            "n_users": 10, "churn_rate": 0.1, "scores": score, "best": "lstm", "best_minus": {},
            "recommended": recommended, "group": {},
            "differences": {"lstm - xgb_weekly": {"pr_auc": {"mean": 0.02, "range": (0.01, 0.03)}}},
        }
    results = {"populations": {"501": population("xgb"), "502": population("lstm")}}
    comparison_report.add_v3_results(results)
    assert results["auc_band"]["met"] is met
    assert results["data_acceptance"] == (
        f"AUC band 0.85-0.93 {'met' if met else 'missed'} on the new populations (R2): "
        f"{auc:.4f} on 501, {auc:.4f} on 502"
    )
    comparison_report.print_report(results)
    printed = capsys.readouterr().out
    assert results["data_acceptance"] in printed
    assert "the populations disagree: none is picked" in printed
    assert "lstm - xgb_weekly in pr_auc: separated" in printed
