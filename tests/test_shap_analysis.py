import numpy as np
import pandas as pd
import pytest
import shap
import xgboost as xgb

from src.evaluation import shap_analysis
from src.evaluation.shap_analysis import (
    compute_shap_values,
    save_summary_plots,
    top_features,
)


@pytest.fixture(scope="module")
def early_stopped():
    """A tiny model that stops early, and the frame it was validated on."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["signal", "weak", "noise"])
    X.loc[::10, "weak"] = np.nan  # the real features contain NaN too
    y = (X["signal"] + rng.normal(scale=1.0, size=300) > 0).astype(int)
    clf = xgb.XGBClassifier(
        n_estimators=60, max_depth=3, learning_rate=0.5, early_stopping_rounds=5,
        eval_metric="logloss", random_state=0, n_jobs=1,
    )
    clf.fit(X[:200], y[:200], eval_set=[(X[200:], y[200:])], verbose=False)
    return clf, X[200:]


@pytest.fixture
def hand_built():
    return shap.Explanation(
        values=np.array([[1.0, -3.0, 0.0], [-1.0, 5.0, 0.0]]),
        base_values=np.zeros(2),
        data=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        feature_names=["small", "big", "unused"],
    )


def test_shap_values_explain_the_early_stopped_prediction(early_stopped):
    clf, X = early_stopped
    # Without extra trees after the best iteration this test would prove nothing.
    assert clf.get_booster().num_boosted_rounds() > clf.best_iteration + 1

    explanation = compute_shap_values(clf, X)

    assert explanation.values.shape == X.shape
    assert list(explanation.feature_names) == list(X.columns)
    log_odds = explanation.values.sum(axis=1) + explanation.base_values
    np.testing.assert_allclose(
        1 / (1 + np.exp(-log_odds)), clf.predict_proba(X)[:, 1], atol=1e-5
    )


def test_shap_values_of_other_trees_are_rejected(early_stopped, monkeypatch):
    clf, X = early_stopped
    all_trees = clf.get_booster().num_boosted_rounds()

    class ExplainsEveryTree:
        def __init__(self, model):
            self.booster = model.get_booster()

        def __call__(self, X):
            contribs = self.booster.predict(
                xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, all_trees)
            )
            return shap.Explanation(values=contribs[:, :-1], base_values=contribs[:, -1])

    monkeypatch.setattr(shap_analysis.shap, "TreeExplainer", ExplainsEveryTree)
    with pytest.raises(ValueError, match="do not add up"):
        compute_shap_values(clf, X)


def test_top_features_ranks_by_mean_absolute_shap(hand_built):
    table = top_features(hand_built)
    assert table["feature"].tolist() == ["big", "small", "unused"]
    assert table["mean_abs_shap"].tolist() == [4.0, 1.0, 0.0]


def test_top_features_share_counts_the_features_that_were_cut(hand_built):
    table = top_features(hand_built, k=1)
    assert table["feature"].tolist() == ["big"]
    assert table["share"].tolist() == [0.8]


def test_save_summary_plots_writes_both_pngs(hand_built, tmp_path):
    import matplotlib.pyplot as plt

    open_before = plt.get_fignums()
    paths = save_summary_plots(hand_built, tmp_path / "new_dir")

    assert set(paths) == {"beeswarm", "bar"}
    for path in paths.values():
        assert path.read_bytes().startswith(b"\x89PNG")
    assert plt.get_fignums() == open_before
