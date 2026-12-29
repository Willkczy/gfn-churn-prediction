"""Constants for Phase 3 dataset construction.

`TRAIN_RATIO` / `VAL_RATIO` define a 70/15/15 stratified split. `SEED` makes
the split deterministic. The prediction window is defined in `src/windows.py`.
"""

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# TEST_RATIO = 1.0 - TRAIN_RATIO - VAL_RATIO = 0.15

SEED = 42

# Only users with a session in this many days before the cutoff are predicted (since v3).
ACTIVE_DAYS = 14
