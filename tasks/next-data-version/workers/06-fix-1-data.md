Two reviewers tried to refute the data part (`6cf1e76`). This is fix round 1 of at most 2 for it. Continue on your branch, on top of `a49c9ae`. The comparison code is under review separately; do not change it here.

For each finding: fix the cause, or explain with evidence why it is wrong. The findings are in the reviewers' words. The coordinator reproduced F1, F3 and F7; the others are confirmed by reading.

| # | Finding | Reproduction |
|---|---|---|
| F1 | `src/dataset/validate.py:162–165`: "The validator accepts consecutive cancellations and first-half downgrades, violating the required event order." (blocking; the second reviewer: "a second cancel after a cancel passes, although a cancel must be the last event", minor) | `PYTHONPATH=. .venv/bin/python scratch/probe.py` in `/Users/willkczy/orca/workspaces/gfn-churn-prediction/v3-review-codex`: three rejections expected, all three are "possible" |
| F2 | `tests/test_v3_rules.py:231`: "C7 and the validator both accept an undated cancellation because comparisons against NaT are false." (important) | same script. **Fix only the validator.** The acceptance test belongs to its author |
| F3 | `src/data_generation/generate_payments.py:77`: "When no payment is refunded, Arrow infers null for refund_date, breaking the required payment_date type on small populations." (blocking) | same script: date32 expected, null found |
| F5 | `configs/feature_spec.md:26,31,35–36,59`: "The spec describes normalized observation averages, a rolling slope and a share of sessions, while the code uses weekly raw ratios, a linear slope and a share of distinct games." (minor, older than your change) | `rg -n 'baseline_avg\|_compute_slope\|array_except\|current_week_games' src`. The features stay as they are, because changing them is out of scope. So correct the text to what the code does, and check each of the statements against the code first |
| F6 | `configs/data_design.md:137`: "Calling cancellations strong predictors overstates the evidence. They cannot occur before the default cutoff." (minor, older than your change) | first possible day of a cancel: day 56 = 2024-02-26 |
| F7 | `src/paths.py:19`: "a mistyped `GFN_DATA_DIR` gives exit 0 with 59 skipped tests; the reason names `data/processed`." (minor) | `GFN_DATA_DIR=/nonexistent/build OMP_NUM_THREADS=1 uv run pytest -q -rs -m data tests/`: an error expected. Without the variable, a missing `data/` must still skip, as in CI |

Not part of this round:
- A session cut exactly at the cutoff by one that starts there (found by both). It follows from the spec. The owner is deciding.
- `DATA_VERSION` in `src/models/retraining.py`. The owner is deciding. In `comparison.py` you have fixed it already.
- R1a has no test: it is a result, measured in step 6.
- `AGENTS.md`: comes with the write-up.

**You may edit:** the files of your first task, and for F7 what the fix needs in `src/paths.py` or `tests/test_data_invariants.py`. Not the acceptance tests `tests/test_v3_*.py`, not `docs/`, not `AGENTS.md`, not `tasks/`. If an acceptance test stands in the way of a fix, stop and ask.

**Done when:**
- F1, F2, F3 and F7 each have a test that fails without the fix. Try the validator on every rule of the spec's section "Subscription events", not only on the two examples
- the trial build is still valid without being built again: the validator passes on it, and generated tables for seed 7 are unchanged except for the type in F3. If a fix changes generated data, say so
- `uv run ruff check src/ tests/` passes, and `GFN_DATA_DIR=<your trial build> OMP_NUM_THREADS=1 uv run pytest -q -rs` passes with only the Spark files skipped
- the Spark tests pass if you changed anything they use (`generate_payments.py` is one)
- everything is committed, one commit for each finding or group of findings

**Speed:** run independent suites at the same time. Two reviewers use the machine too: at most one heavy job from you at a time.

**Report,** at most 400 words: for each finding, fixed (commit, and the test that shows it) or why not; evidence with raw output, longer output in `scratch/` with absolute paths; what you did not verify; what you noticed. A failing check is a result to report, not a failed task.
