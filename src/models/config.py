"""Phase 4 model hyperparameters and paths.

All seeds default to 42 (matches the Phase 3 split seed). Hyperparameters
were chosen by the rationale documented at the top of each model module —
update the docstring there if you tune them.
"""

# Re-exported: the modules in src/models/ import their paths from this config.
from src.paths import MLRUNS_DIR, MODELS_DIR, PROCESSED_DIR  # noqa: F401

SEED = 42

# Which generation of the synthetic data is currently in data/. Logged as an
# MLflow tag so runs on different data are never compared by accident.
# "v1-easy" = pre-hardening data; "v2-hardened" = regenerated in M4 (2026-12-24);
# "v2.1-feature-fix" = same raw data, users, labels and splits as v2, with two feature bugs
# fixed (2026-12-26). It inherits v2's missed AUC band: waived by the owner, not passed.
# "v3" = generator bugs and the leak at the cutoff fixed, only users who still play are predicted
# (configs/data_design.md, "v3"). The code builds v3 since 2026-12-28; data/ holds v2.1 until the
# owner accepts the v3 build. Not comparable with v2 or v2.1: other sessions, other users.
# The Phase 4 notebooks and models/xgboost_v2*, lstm_v1*, ensemble_v1* belong to v2-hardened.
# Rerunning those notebooks now would train on other data and overwrite the v2 files.
DATA_VERSION = "v3"

# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------
XGB_PARAMS: dict = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "eval_metric": "aucpr",
    "early_stopping_rounds": 30,
    "tree_method": "hist",
    "random_state": SEED,
    # scale_pos_weight is computed from the training set at fit time
}

# ---------------------------------------------------------------------------
# LSTM
# ---------------------------------------------------------------------------
LSTM_PARAMS: dict = {
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.3,
    "head_hidden": 32,
}

LSTM_TRAIN_PARAMS: dict = {
    "batch_size": 256,
    "max_epochs": 30,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "lr_scheduler_factor": 0.5,
    "lr_scheduler_patience": 3,
    "early_stopping_patience": 5,  # epochs on val PR-AUC plateau
    "grad_clip_norm": 1.0,
}

# Fixed and committed before the first LSTM training run; do not change them after
# seeing results. The first seed is the model saved as `lstm_v1`, whatever it scores.
# The other four only measure how much the numbers move by chance. All five are scored
# on test together, once, at the final evaluation.
LSTM_SEEDS: tuple[int, ...] = (SEED, 0, 1, 2, 3)

# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------
# Candidate shares of XGBoost in the weighted average. 0.0 is the LSTM alone, 1.0 XGBoost alone.
ENSEMBLE_WEIGHTS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
# Pre-registered on 2026-07-05 (IMPLEMENTATION_PLAN.md, M7): models are compared on
# recall at this precision, with the threshold chosen on val.
PRECISION_FLOOR = 0.75
# Same criterion: on test, the ensemble's recall has to beat XGBoost v2's by this much.
MIN_RECALL_GAIN = 0.02
