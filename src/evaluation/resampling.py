"""Compare models on one test population: scores, 95% ranges, and the recommendation rule.

The rules are in `docs/model_comparison_plan.md`. A range covers two sources of chance: which
users are in the test data, and which random seeds the models were trained with.

`resample_users` scores every model on users drawn with replacement. Drawing a user twice is
the same as giving that user weight 2, so the scores are sorted once and each resample only
changes the weights. Seeds are resampled afterwards from the stored scores (`draw_seeds`,
`difference_samples`), because that needs no new scoring.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from joblib import Parallel, delayed

METRICS = ("pr_auc", "roc_auc", "recall_at_share", "brier", "brier_calibrated", "group_roc_auc")
_RESAMPLES_PER_CHUNK = 250  # one task each; every task has its own random stream


class RankedScores:
    """One score per user, sorted once, so that it can be evaluated quickly for many weightings.

    Users with the same score form one step of the curves, as in scikit-learn. Everything that
    does not depend on the weights is prepared here. `evaluate` then needs one running total over
    all users; the rest is computed on the churners only.
    """

    def __init__(self, y: np.ndarray, score: np.ndarray):
        y, score = np.asarray(y), np.asarray(score)
        self._order = np.argsort(-score, kind="stable")
        last = np.append(np.flatnonzero(np.diff(score[self._order])), len(score) - 1)
        step = np.searchsorted(last, np.arange(len(score)))
        # First and one-past-last position of the step that each sorted position belongs to.
        self._start = np.append(0, last[:-1] + 1)[step]
        self._stop = last[step] + 1

        self._churners = np.flatnonzero(y[self._order])  # sorted positions
        self._churner_users = self._order[self._churners]
        self._churner_start = self._start[self._churners]
        self._churner_stop = self._stop[self._churners]
        self._hits_start = np.searchsorted(self._churners, self._churner_start)
        self._hits_stop = np.searchsorted(self._churners, self._churner_stop)

    def evaluate(self, weights: np.ndarray, share: float) -> tuple[float, float, float]:
        """Return (PR-AUC, ROC-AUC, recall when flagging the top `share` of the users).

        If the cut falls inside a group of tied users, they count proportionally. That is the
        average result of breaking the tie at random.
        """
        weights = np.asarray(weights, dtype=np.float64)
        # Entry i: users (churners) among the first i sorted users (churners).
        flagged = np.append(0.0, np.cumsum(weights.take(self._order)))
        w = weights.take(self._churner_users)
        hits = np.append(0.0, np.cumsum(w))
        total, positives = flagged[-1], hits[-1]
        negatives = total - positives

        flagged_stop, hits_stop = flagged[self._churner_stop], hits[self._hits_stop]
        precision = hits_stop / np.maximum(flagged_stop, 1)
        pr_auc = np.dot(w, precision) / positives

        # Share of non-churners ranked below each churner; ties count half.
        above = flagged[self._churner_start] - hits[self._hits_start]
        above_or_tied = flagged_stop - hits_stop
        roc_auc = np.dot(w, negatives - (above + above_or_tied) / 2) / (positives * negatives)

        n_flag = round(share * total)
        if n_flag == 0:
            return float(pr_auc), float(roc_auc), 0.0
        cut = np.searchsorted(flagged[1:], n_flag)  # the user who fills the last place
        start, stop = self._start[cut], self._stop[cut]
        hits_before, hits_after = hits[np.searchsorted(self._churners, [start, stop])]
        filled = (n_flag - flagged[start]) / (flagged[stop] - flagged[start])
        recall = (hits_before + filled * (hits_after - hits_before)) / positives
        return float(pr_auc), float(roc_auc), float(recall)


class ModelScorer:
    """All `METRICS` of one trained model on one test population."""

    def __init__(
        self,
        y: np.ndarray,
        score: np.ndarray,
        calibrated: np.ndarray,
        in_group: np.ndarray,
        share: float,
    ):
        y = np.asarray(y)
        self._share = share
        self._all = RankedScores(y, score)
        self._in_group = np.flatnonzero(in_group)
        self._group = RankedScores(y[self._in_group], np.asarray(score)[self._in_group])
        self._squared_error = np.stack(
            [(np.asarray(p, dtype=np.float64) - y) ** 2 for p in (score, calibrated)]
        )

    def __call__(self, weights: np.ndarray) -> np.ndarray:
        """`weights` holds how often each user was drawn. All ones = the data as it is."""
        weights = np.asarray(weights, dtype=np.float64)
        pr_auc, roc_auc, recall = self._all.evaluate(weights, self._share)
        brier = self._squared_error @ weights / weights.sum()
        _, group_roc_auc, _ = self._group.evaluate(weights[self._in_group], self._share)
        return np.array([pr_auc, roc_auc, recall, *brier, group_roc_auc])


def _score_chunk(
    scorers: Sequence[ModelScorer], n_users: int, n: int, seed: np.random.SeedSequence
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(scorers), len(METRICS)))
    for i in range(n):
        weights = np.bincount(rng.integers(0, n_users, n_users), minlength=n_users)
        for j, scorer in enumerate(scorers):
            out[i, j] = scorer(weights)
    return out


def resample_users(
    scorers: Sequence[ModelScorer], n_users: int, n_resamples: int, seed: int, n_jobs: int = 1
) -> np.ndarray:
    """Score all models on `n_resamples` draws of the users, the same users for every model.

    Returns (n_resamples, n_scorers, n_metrics). The result does not depend on `n_jobs`.
    """
    sizes = [_RESAMPLES_PER_CHUNK] * (n_resamples // _RESAMPLES_PER_CHUNK)
    if n_resamples % _RESAMPLES_PER_CHUNK:
        sizes.append(n_resamples % _RESAMPLES_PER_CHUNK)
    streams = np.random.SeedSequence(seed).spawn(len(sizes))
    chunks = Parallel(n_jobs=n_jobs)(
        delayed(_score_chunk)(scorers, n_users, n, s) for n, s in zip(sizes, streams)
    )
    return np.concatenate(chunks)


def draw_seeds(n_resamples: int, n_models: int, n_seeds: int, seed: int) -> np.ndarray:
    """Positions of the seeds drawn with replacement: (n_resamples, n_models, n_seeds)."""
    # The extra 1 keeps this stream apart from the user draws of `resample_users`.
    return np.random.default_rng([seed, 1]).integers(0, n_seeds, (n_resamples, n_models, n_seeds))


def mean_over_drawn_seeds(samples: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """`samples` is (n_resamples, n_seeds) for one model; average the drawn seeds per row."""
    return np.take_along_axis(samples, drawn, axis=1).mean(axis=1)


def difference_samples(
    samples: np.ndarray, drawn: np.ndarray, a: int, b: int, same_seeds: bool
) -> np.ndarray:
    """Resampled (mean score of model `a`) - (mean score of model `b`).

    `samples` is (n_resamples, n_models, n_seeds) for one metric. With `same_seeds` both models
    use the seeds drawn for `a`: right when one model is built from the other.
    """
    drawn_b = drawn[:, a] if same_seeds else drawn[:, b]
    return mean_over_drawn_seeds(samples[:, a], drawn[:, a]) - mean_over_drawn_seeds(
        samples[:, b], drawn_b
    )


def percentile_range(samples: np.ndarray, interval: float) -> tuple[float, float]:
    tail = (1 - interval) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return float(low), float(high)


def pick_best(means: Mapping[str, float], candidates: Sequence[str]) -> str:
    """The candidate with the highest mean score; the simpler one on an exact tie."""
    return max(candidates, key=lambda m: means[m])


def recommend(upper_ends: Mapping[str, float], candidates: Sequence[str], margin: float) -> str:
    """The first candidate, from simple to complex, that is shown to be good enough.

    `upper_ends[m]` is the upper end of the range of (best - m). It is 0 for the best model
    itself, so there is always a recommendation. The end has to be strictly below `margin`.
    """
    for model in candidates:
        if upper_ends[model] < margin:
            return model
    raise ValueError("No candidate qualifies; the best model must have an upper end of 0")
