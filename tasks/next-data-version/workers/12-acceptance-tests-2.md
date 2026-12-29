Two corrections to your acceptance tests for `v3`. The reviewers of the implementation found them. The criteria do not change: the tests get stricter where they did not yet check what `tasks/next-data-version/acceptance.md` demands.

The implementation now exists. Work on top of it, in your worktree: `git switch -c Willkczy/v3-acceptance-tests-2 99e17cc`.

| # | Finding | Expected |
|---|---|---|
| F2 | `event_rule_breaks` in `tests/test_v3_rules.py` (about line 231): a cancel, upgrade, downgrade or renewal **without a date** breaks no C7 rule, because every comparison with a missing date is false | An event without a date breaks a C7 rule. Say in the rule's name or comment that this is part of "on a day possible for its kind" |
| F7 | With a mistyped `GFN_DATA_DIR`, `tests/test_v3_build.py` alone skips 21 tests and ends with exit 0. In `tests/test_v3_features_spark.py:156–159` the tests on the build skip in the same way. C1 and C10 demand that nothing else is skipped | If `GFN_DATA_DIR` is set and the build is missing or incomplete, both files end with an error that names the folder. Without the variable, missing data is still skipped, as in CI. `tests/test_data_invariants.py` (commit `e2e5cb1`) does it like that |

Also look for the same weakness as F2 in the other rule functions of `tests/test_v3_rules.py` (missing values that silently count as correct: times, dates, ids, amounts). Fix it only where an approved criterion clearly covers it, and list what you left.

**Not part of this task:** the owner is still deciding whether a session that ends exactly at the cutoff counts as ended. Do not change anything about that rule.

**You may edit:** `tests/test_v3_rules.py`, `tests/test_v3_build.py`, `tests/test_v3_generation.py`, `tests/test_v3_dataset.py`, `tests/test_v3_features_spark.py`. No code in `src/`, no other test, no document. If the implementation fails a corrected test, do not work around it: report it.

**Done when:**
- a planted event without a date, for each of the four kinds, is caught, and this is shown to fail on `99e17cc`
- a mistyped folder and one with a missing table give a non-zero exit in both files; the right folder passes; without the variable and without data the tests skip as before
- `GFN_DATA_DIR=/Users/willkczy/Projects/gfn-churn-prediction/scratch/v3_trial_seed7 OMP_NUM_THREADS=1 uv run pytest -q -rs` passes with only the 3 Spark files skipped. That folder is read-only: never write to it
- the Spark tests pass with the same folder, nothing skipped, with the C10 command. Set `JAVA_HOME=/opt/homebrew/opt/openjdk@11 PYSPARK_SUBMIT_ARGS="--driver-memory 4g pyspark-shell" SPARK_LOCAL_IP=127.0.0.1`
- `uv run ruff check src/ tests/` passes and everything is committed

**Speed:** run independent parts of the uv suite at the same time, but Spark on its own. Other rules as in your first task; no sessions with seed 42 for the real users table, nothing written to `data/`, `models/` or `docs/`.

**Report,** at most 250 words: for each finding, the commit and the evidence (raw output, longer output in `scratch/` with absolute paths); what else you found and left; what you did not verify. A failing check is a result to report, not a failed task.
