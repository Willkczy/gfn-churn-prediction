import json

import numpy as np
import pytest

from src.models.evaluate import compute_metrics, find_best_threshold, recall_at_precision


def test_compute_metrics_hand_checked_confusion_matrix():
    # threshold 0.5: preds = [0, 1, 0, 1, 1] vs true = [0, 1, 1, 0, 1]
    # tn=1 (idx0), fn=1 (idx2), fp=1 (idx3), tp=2 (idx1,4)
    y_true = np.array([0, 1, 1, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.4, 0.6, 0.8])

    metrics = compute_metrics(y_true, y_proba, threshold=0.5)

    cm = metrics["confusion_matrix"]
    assert (cm["tn"], cm["fp"], cm["fn"], cm["tp"]) == (1, 1, 1, 2)
    precision = 2 / (2 + 1)
    recall = 2 / (2 + 1)
    expected_f1 = 2 * precision * recall / (precision + recall)
    assert metrics["f1"] == pytest.approx(expected_f1)
    assert metrics["precision"] == pytest.approx(precision)
    assert metrics["recall"] == pytest.approx(recall)
    assert metrics["threshold"] == pytest.approx(0.5)
    assert metrics["n_samples"] == 5
    assert metrics["n_positive"] == 3


def test_find_best_threshold_known_optimum():
    # Perfect separation at 0.5: score < 0.5 -> negative, score >= 0.5 -> positive.
    # F1 = 1.0 for any threshold in (0.3, 0.7]; the sweep should land in that band.
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

    threshold, best_f1 = find_best_threshold(y_true, y_proba, metric="f1")

    assert 0.05 <= threshold <= 0.95
    assert best_f1 == pytest.approx(1.0)
    assert 0.3 < threshold <= 0.7


def test_find_best_threshold_can_use_a_score_on_the_grid():
    # Only a threshold above 0.299 and not above 0.300 is right for both users.
    threshold, best_f1 = find_best_threshold(np.array([1, 0]), np.array([0.300, 0.299]))

    assert (threshold, best_f1) == (0.30, 1.0)


def test_metrics_dict_round_trips_through_json():
    y_true = np.array([0, 1, 1, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.4, 0.6, 0.8])

    metrics = compute_metrics(y_true, y_proba, threshold=0.5)
    round_tripped = json.loads(json.dumps(metrics))

    assert round_tripped == metrics


# Sorted by score, the labels are 1 1 0 1 0 1 0. Flagging the top k gives
# precision 1/1, 2/2, 2/3, 3/4, 3/5, 4/6, 4/7 and recall 1/4, 2/4, 2/4, 3/4, 3/4, 4/4, 4/4.
RANKED_Y = np.array([1, 1, 0, 1, 0, 1, 0])
RANKED_PROBA = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])


@pytest.mark.parametrize(
    ("floor", "expected_recall", "expected_threshold"),
    [
        (0.75, 0.75, 0.6),  # precision is exactly at the floor; it dipped to 2/3 before that
        (0.76, 0.50, 0.8),
        (0.60, 1.00, 0.4),
        (0.0, 1.00, 0.4),  # 0.3 also has recall 1, but flags one more non-churner
    ],
)
def test_recall_at_precision_known_answers(floor, expected_recall, expected_threshold):
    order = np.random.default_rng(0).permutation(len(RANKED_Y))  # input order must not matter

    recall, threshold = recall_at_precision(RANKED_Y[order], RANKED_PROBA[order], floor)

    assert recall == pytest.approx(expected_recall)
    assert threshold == pytest.approx(expected_threshold)


def test_recall_at_precision_threshold_reproduces_the_recall():
    rng = np.random.default_rng(1)
    y_true = (rng.random(500) < 0.2).astype(int)
    # float32 with ties, like the model outputs
    y_proba = np.round(0.3 * y_true + 0.7 * rng.random(500), 2).astype(np.float32)

    recall, threshold = recall_at_precision(y_true, y_proba, 0.6)
    metrics = compute_metrics(y_true, y_proba, threshold=threshold)

    assert metrics["recall"] == pytest.approx(recall)
    assert metrics["precision"] >= 0.6


def test_recall_at_precision_unreachable_floor_warns():
    # The highest score belongs to a non-churner, so precision never exceeds 1/2.
    y_true = np.array([0, 1, 0])
    y_proba = np.array([0.9, 0.8, 0.1])

    with pytest.warns(UserWarning, match="precision 0.9"):
        recall, threshold = recall_at_precision(y_true, y_proba, 0.9)

    assert recall == 0.0
    assert np.isnan(threshold)
