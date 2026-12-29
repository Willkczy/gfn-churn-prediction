"""The comparison on a tiny artificial population, from the dataset files to the recommendation."""

import json

import numpy as np
import pandas as pd
import pytest

from src.dataset import pipeline as dataset_pipeline
from src.dataset.aggregation import STATIC_COLS
from src.evaluation import comparison_report
from src.models import comparison
from src.models.comparison import WEEKLY_COLS, calibrate, fit_calibration, weekly_table
from src.models.comparison_config import CANDIDATES, MODELS
from src.windows import DEFAULT_WINDOWS

SEEDS = (42, 0)
NEW = 1001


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
    paths = {"models_dir": root / "models", "frozen_path": root / "frozen.json"}
    frozen = comparison.train(processed, seeds=SEEDS, **paths)
    comparison.score(root / "new", holdout_seeds=(NEW,), **paths)
    return root, raw, processed, paths, frozen


def _read(paths, which):
    path = paths["models_dir"] / f"{comparison.PREFIX}_predictions_{which}.parquet"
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
        comparison.train(processed, seeds=SEEDS, **paths)
    with pytest.raises(FileExistsError, match="Already scored"):
        comparison.score(root / "new", holdout_seeds=(NEW,), **paths)


def test_a_repeated_run_writes_only_to_its_own_folder(monkeypatch, tmp_path, capsys):
    """The frozen choices of the saved comparison are in git, so without the option it stops."""
    with pytest.raises(FileExistsError, match="Already trained"):
        comparison.main(["train"])

    calls = {}
    monkeypatch.setattr(comparison, "train", lambda **kw: calls.update(train=kw) or {"models": {}})
    monkeypatch.setattr(comparison, "score", lambda **kw: calls.update(score=kw))
    monkeypatch.setattr(comparison_report, "report", lambda **kw: calls.update(report=kw))
    monkeypatch.setattr(comparison_report, "print_report", lambda results: None)
    for main, step in ((comparison.main, ["train"]), (comparison.main, ["score"]),
                       (comparison_report.main, [])):
        main([*step, "--output-dir", str(tmp_path)])

    assert calls["train"] == calls["score"]
    assert calls["train"].items() <= calls["report"].items()
    assert calls["report"]["models_dir"] == tmp_path
    assert {p.parent for k, p in calls["report"].items() if k != "models_dir"} == {tmp_path}


def test_a_model_changed_after_freezing_is_refused(trained, tmp_path):
    _, _, _, paths, frozen = trained
    changed = {**frozen, "sha256": {**frozen["sha256"]}}
    name = next(iter(changed["sha256"]))
    changed["sha256"][name] = "0" * 64
    (tmp_path / "frozen.json").write_text(json.dumps(changed))

    with pytest.raises(ValueError, match=name):
        comparison.load_frozen(tmp_path / "frozen.json", paths["models_dir"])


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
