"""The smoke test has to fail on a broken pipeline, otherwise a green run says nothing."""

import numpy as np
import pandas as pd
import pytest

from src.data_generation.generate_users import SCALE, generate_users
from src.models import training_smoke


def _split(n, seed, shuffle_labels=False):
    """A weak and a strong feature. `shuffle_labels` mimics labels joined to the wrong users."""
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 7 == 0).astype(int)
    X = pd.DataFrame({"strong": y * 2.0 + rng.normal(size=n), "weak": y + rng.normal(size=n)})
    if shuffle_labels:
        y = rng.permutation(y)
    return X, pd.Series(y)


@pytest.fixture
def run_on(monkeypatch, tmp_path):
    def run(**kwargs):
        splits = {"train": _split(1_400, 0, **kwargs), "val": _split(300, 1), "test": _split(300, 2)}
        monkeypatch.setattr(training_smoke, "load_xgb_split", lambda s, _: splits[s])
        return training_smoke.main(["--processed-dir", str(tmp_path)])

    return run


def test_passes_when_the_labels_belong_to_the_features(run_on, capsys):
    assert run_on() == 0
    assert "PASS" in capsys.readouterr().out


def test_fails_when_the_training_labels_are_shuffled(run_on, capsys):
    assert run_on(shuffle_labels=True) == 1
    assert "ROC-AUC" in capsys.readouterr().err


@pytest.mark.parametrize(
    "roc_auc, pr_auc, n_problems",
    [(0.80, 0.20, 0), (0.79, 0.20, 1), (0.80, 0.19, 1), (0.50, 0.10, 2), (float("nan"), 0.5, 1)],
)
def test_floors(roc_auc, pr_auc, n_problems):
    metrics = {"n_samples": 100, "n_positive": 10, "roc_auc": roc_auc, "pr_auc": pr_auc}
    assert len(training_smoke.problems(metrics)) == n_problems


def test_tiny_scale_has_every_persona():
    users = generate_users("tiny")
    assert len(users) == SCALE["tiny"] == 2_000
    assert users["persona"].nunique() == 4
