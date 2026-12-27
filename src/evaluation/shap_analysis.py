"""SHAP explanations for the tree models (which features drive a prediction).

A SHAP value is one feature's contribution to one user's score, in log-odds: positive
pushes the prediction towards churn, negative away from it. For each user the values add
up to the model's raw score minus `base_values` (the average raw score).

SHAP describes what the *model* uses. It does not show that a feature causes churn.

Threshold and metric utilities live in `src.models.evaluate`, not here.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb


def compute_shap_values(clf: xgb.XGBClassifier, X: pd.DataFrame) -> shap.Explanation:
    """Explain `clf` on every row of `X` with TreeExplainer.

    An early-stopped booster still holds the trees grown after its best iteration, but
    `predict_proba` ignores them. The check below fails if SHAP explained a different set
    of trees than the one that makes the predictions.
    """
    explanation = shap.TreeExplainer(clf)(X)

    explained = explanation.values.sum(axis=1) + explanation.base_values
    predicted = clf.predict(X, output_margin=True)
    max_error = float(np.abs(explained - predicted).max())
    if max_error > 1e-3:
        raise ValueError(
            f"SHAP values do not add up to the model output (max error {max_error:.4f})"
        )
    return explanation


def top_features(explanation: shap.Explanation, k: int = 15) -> pd.DataFrame:
    """Return the `k` most used features, ranked by mean |SHAP|.

    `share` is the feature's part of the total mean |SHAP| over *all* features.
    """
    importance = pd.Series(
        np.abs(explanation.values).mean(axis=0), index=list(explanation.feature_names)
    )
    table = pd.DataFrame({"mean_abs_shap": importance, "share": importance / importance.sum()})
    table.index.name = "feature"
    return table.sort_values("mean_abs_shap", ascending=False).head(k).reset_index()


def save_summary_plots(
    explanation: shap.Explanation, out_dir: Path, max_display: int = 15
) -> dict[str, Path]:
    """Write `shap_beeswarm.png` and `shap_bar.png` to `out_dir` and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for name, draw in [("beeswarm", shap.plots.beeswarm), ("bar", shap.plots.bar)]:
        # The last row of each plot is the sum of the features that are not listed.
        ax = draw(explanation, max_display=max_display + 1, show=False)
        paths[name] = out_dir / f"shap_{name}.png"
        ax.figure.savefig(paths[name], dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(ax.figure)
    return paths
