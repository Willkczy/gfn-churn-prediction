"""Fixed settings of the model comparisons. The rules are in `docs/model_comparison_plan.md`.

Committed together with that plan, before any model was trained and before the new test data
was generated. Do not change this file after seeing results.

There are two comparisons with the same models, measures and rule: `V2_1` (done, its results are in
`docs/model_comparison.md`) and `V3` (`tasks/next-data-version/spec.md`, "Comparison"), added before any
v3 model was trained. The constants outside the two describe both, or V2_1 where they say so.

Model settings are not repeated here: XGBoost, LSTM and ensemble use `XGB_PARAMS`,
`LSTM_PARAMS`, `LSTM_TRAIN_PARAMS`, `ENSEMBLE_WEIGHTS` and `PRECISION_FLOOR` from
`src.models.config` as they are. There is no hyperparameter search.
"""

from dataclasses import dataclass
from pathlib import Path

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

# V2_1: the five seeds already used in Phase 4 and for the v2.1 check, so that `xgb` can be compared
# with its known val scores. Every seed counts, whatever it scores.
COMPARISON_SEEDS: tuple[int, ...] = (42, 0, 1, 2, 3)

# New here, because the project had no logistic regression. scikit-learn defaults, except for
# the class weights (all other models weight the classes too) and enough iterations to converge.
LOGREG_PARAMS: dict = {"C": 1.0, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 5000}

# ---------------------------------------------------------------------------
# New test data
# ---------------------------------------------------------------------------
# V2_1: generator seeds. Two separate populations of 50,000 users that reuse the same user_ids:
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

# V2_1: new artifacts are written to models/<PREFIX>_*.
PREFIX = "comparison_v2_1"


# ---------------------------------------------------------------------------
# The two comparisons
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Comparison:
    """What differs between the comparisons."""

    data_version: str
    data_acceptance: str  # what is known about the AUC band when the models are frozen
    seeds: tuple[int, ...]  # model seeds
    prefix: str  # files are models/<prefix>_*
    frozen_path: Path
    holdout_seeds: tuple[int, ...] | None  # None: chosen by the owner after the freeze
    forbidden_holdout_seeds: tuple[int, ...] = ()
    # Since v3 only users who played in weeks 7-8 are predicted, and the AUC band is a result (R2).
    is_v3: bool = False


# Its own version and waiver, not those of src/models/config.py, which describe the current data.
V2_1 = Comparison(
    data_version="v2.1-feature-fix",
    data_acceptance="AUC band missed on v2 (XGBoost v2 test 0.9400, band 0.85-0.93), waived",
    seeds=COMPARISON_SEEDS,
    prefix=PREFIX,
    frozen_path=REPO_ROOT / "docs" / "model_comparison_frozen.json",
    holdout_seeds=HOLDOUT_SEEDS,
)

# R2 in tasks/next-data-version/acceptance.md: ROC-AUC of `xgb`, mean of the seeds. Both ends count as
# inside. It is met only if both populations are inside.
AUC_BAND: tuple[float, float] = (0.85, 0.93)
AUC_BAND_MODEL = "xgb"
# R4: separated only if the 95% range of the first minus the second in PR-AUC excludes 0 on the same
# side in both populations.
SEPARATION_PAIR: tuple[str, str] = ("lstm", "xgb_weekly")
N_HOLDOUTS = 2  # R2 and R4 need exactly two populations

V3 = Comparison(
    data_version="v3",
    data_acceptance="AUC band 0.85-0.93 is measured at scoring, on both new populations (R2)",
    seeds=(42, *range(19)),
    prefix="comparison_v3",
    frozen_path=REPO_ROOT / "docs" / "model_comparison_v3_frozen.json",
    holdout_seeds=None,
    # 7: trial builds. 42: the training data. 1001 and 1002: already scored.
    forbidden_holdout_seeds=(7, 42, 1001, 1002),
    is_v3=True,
)

COMPARISONS: dict[str, Comparison] = {"v2.1": V2_1, "v3": V3}
