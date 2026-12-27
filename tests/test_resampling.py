import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.evaluation.resampling import (
    METRICS,
    ModelScorer,
    RankedScores,
    difference_samples,
    draw_seeds,
    percentile_range,
    pick_best,
    recommend,
    resample_users,
)


def _users(n=400, seed=0):
    """Labels and scores with many ties, like a boosted model with few trees."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    return y, np.round((y * 0.3 + rng.random(n)) * 30) / 40


def test_scores_equal_scikit_learn_when_users_are_drawn_more_than_once():
    y, score = _users()
    weights = np.random.default_rng(1).integers(0, 4, len(y))
    repeated = np.repeat(np.arange(len(y)), weights)

    pr_auc, roc_auc, _ = RankedScores(y, score).evaluate(weights, share=0.2)

    assert pr_auc == pytest.approx(average_precision_score(y[repeated], score[repeated]))
    assert roc_auc == pytest.approx(roc_auc_score(y[repeated], score[repeated]))


def test_recall_at_share_flags_the_highest_scores():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    score = np.arange(10, 0, -1)

    _, _, recall = RankedScores(y, score).evaluate(np.ones(10, dtype=int), share=0.3)

    assert recall == pytest.approx(2 / 3)  # users 0, 1, 2 are flagged


def test_users_tied_at_the_cut_count_proportionally():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    score = np.array([9, 5, 5, 5, 5, 1, 1, 1, 1, 1])

    _, _, recall = RankedScores(y, score).evaluate(np.ones(10, dtype=int), share=0.3)

    # User 0, then 2 of the 4 tied users, who contain one churner: (1 + 2/4) of 2 churners.
    assert recall == pytest.approx(0.75)


def test_model_scorer_reports_every_metric():
    y, score = _users()
    calibrated = score / 3
    in_group = np.arange(len(y)) % 2 == 0
    result = dict(
        zip(METRICS, ModelScorer(y, score, calibrated, in_group, 0.2)(np.ones(len(y), dtype=int)))
    )

    assert result["pr_auc"] == pytest.approx(average_precision_score(y, score))
    assert result["brier"] == pytest.approx(np.mean((score - y) ** 2))
    assert result["brier_calibrated"] == pytest.approx(brier_score_loss(y, calibrated))
    assert result["group_roc_auc"] == pytest.approx(roc_auc_score(y[in_group], score[in_group]))


def _scorers(n_models=2):
    y, score = _users()
    return [ModelScorer(y, score, score / 2, score > 0.5, 0.2) for _ in range(n_models)], len(y)


def test_every_model_is_scored_on_the_same_drawn_users():
    scorers, n = _scorers()

    samples = resample_users(scorers, n, n_resamples=20, seed=3)

    np.testing.assert_array_equal(samples[:, 0], samples[:, 1])
    assert len(np.unique(samples[:, 0, 0])) == 20  # and the users do change between resamples


def test_resampling_does_not_depend_on_the_number_of_processes():
    scorers, n = _scorers(1)

    one = resample_users(scorers, n, n_resamples=300, seed=3, n_jobs=1)
    two = resample_users(scorers, n, n_resamples=300, seed=3, n_jobs=2)

    assert one.shape == (300, 1, len(METRICS))
    np.testing.assert_array_equal(one, two)


# Two resamples, two models, three seeds.
SAMPLES = np.array([[[1.0, 2.0, 3.0], [0.0, 0.0, 6.0]], [[1.0, 1.0, 4.0], [3.0, 0.0, 0.0]]])
DRAWN = np.array([[[0, 0, 0], [2, 2, 2]], [[2, 2, 0], [0, 1, 2]]])


def test_models_use_their_own_drawn_seeds():
    result = difference_samples(SAMPLES, DRAWN, a=0, b=1, same_seeds=False)

    np.testing.assert_allclose(result, [1 - 6, 3 - 1])


def test_linked_models_use_the_same_drawn_seeds():
    result = difference_samples(SAMPLES, DRAWN, a=0, b=1, same_seeds=True)

    np.testing.assert_allclose(result, [1 - 0, 3 - 1])


def test_seeds_that_disagree_make_the_range_wider():
    # No difference between users, so the whole width comes from the seeds.
    steady, shaky = np.full(5, 0.7), np.array([0.6, 0.7, 0.7, 0.7, 0.8])
    samples = np.tile(np.stack([steady, shaky]), (4000, 1, 1))
    drawn = draw_seeds(4000, n_models=2, n_seeds=5, seed=0)

    low, high = percentile_range(difference_samples(samples, drawn, 1, 0, False), 0.95)

    assert drawn.min() == 0 and drawn.max() == 4
    assert -0.07 < low < -0.03 and 0.03 < high < 0.07


ORDER = ("a", "b", "c")


@pytest.mark.parametrize(
    ("upper_ends", "expected"),
    [
        ({"a": 0.009, "b": 0.002, "c": 0.0}, "a"),  # the simplest is good enough
        ({"a": 0.010, "b": 0.002, "c": 0.0}, "b"),  # exactly on the margin is not below it
        ({"a": 0.030, "b": 0.020, "c": 0.0}, "c"),  # only the best is left
        ({"a": 0.0, "b": -0.001, "c": 0.5}, "a"),  # the simplest is the best
        ({"a": 0.030, "b": 0.0, "c": 0.001}, "b"),  # the best comes first, stop there
    ],
)
def test_recommend_takes_the_simplest_model_below_the_margin(upper_ends, expected):
    assert recommend(upper_ends, ORDER, margin=0.01) == expected


def test_pick_best_ignores_models_that_are_not_candidates():
    assert pick_best({"base": 0.9, "a": 0.5, "b": 0.7, "c": 0.7}, ORDER) == "b"
