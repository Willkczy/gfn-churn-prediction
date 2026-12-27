"""Fixed settings of the model comparison. The rules are in `docs/model_comparison_plan.md`.

Committed together with that plan, before any model was trained and before the new test data
was generated. Do not change this file after seeing results.

Model settings are not repeated here: XGBoost, LSTM and ensemble use `XGB_PARAMS`,
`LSTM_PARAMS`, `LSTM_TRAIN_PARAMS`, `ENSEMBLE_WEIGHTS` and `PRECISION_FLOOR` from
`src.models.config` as they are. There is no hyperparameter search.
"""

from src.paths import REPO_ROOT

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
BASELINE = "logreg"  # the minimum standard; never recommended by the rule
# Ordered from simple to complex: A, B, C, D in the plan. The rule walks this order.
CANDIDATES: tuple[str, ...] = ("xgb", "xgb_weekly", "lstm", "ensemble")
MODELS: tuple[str, ...] = (BASELINE, *CANDIDATES)

# The ensemble with seed s averages these two models, both trained with seed s.
ENSEMBLE_PARTS: tuple[str, str] = ("xgb", "lstm")

# The five seeds already used in Phase 4 and for the v2.1 check, so that `xgb` can be compared
# with its known val scores. Every seed counts, whatever it scores.
COMPARISON_SEEDS: tuple[int, ...] = (42, 0, 1, 2, 3)

# New here, because the project had no logistic regression. scikit-learn defaults, except for
# the class weights (all other models weight the classes too) and enough iterations to converge.
LOGREG_PARAMS: dict = {"C": 1.0, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 5000}

# ---------------------------------------------------------------------------
# New test data
# ---------------------------------------------------------------------------
# Generator seeds. Two separate populations of 50,000 users that reuse the same user_ids:
# never join or pool them.
HOLDOUT_SEEDS: tuple[int, ...] = (1001, 1002)
# scratch/ is gitignored; `.gitignore` does not cover new folders under data/.
HOLDOUT_DIR = REPO_ROOT / "scratch" / "holdout"

# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
PRIMARY_METRIC = "pr_auc"
# Recommend the simplest candidate for which the 95% range of (best - candidate) in the
# primary metric ends below this value.
MARGIN = 0.01
INTERVAL = 0.95
N_RESAMPLES = 10_000
RESAMPLING_SEED = 20261226

# New artifacts are written to models/<PREFIX>_*.
PREFIX = "comparison_v2_1"
