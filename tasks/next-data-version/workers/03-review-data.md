Try to refute this change. Assume it contains an error and look for it.

**Target:** the diff `git diff f4941bf...6cf1e76`: data version `v3`, that is the data generation, the features, the dataset, the validator, their tests and `configs/*.md`. Your worktree is at that state.
**Measure it against:** `tasks/next-data-version/spec.md` and `tasks/next-data-version/acceptance.md`. The section "Comparison" of the spec is not part of this change; it is written separately.
**Do not read** `tasks/next-data-version/log.md` or `tasks/next-data-version/workers/`. They contain the author's reasoning.

**Look for, in this order:**
1. Information from after the prediction cutoff in a feature. Also in columns that describe a whole session, in normalization over all users, and in anything fitted on val or test users.
2. `persona` or something derived from it among the features.
3. 0-indexed weeks, windows shifted by one, sessions at a boundary.
4. Users who fall out or get a wrong default: no sessions, no payments, one week only.
5. Tests that cannot fail, are skipped, or repeat the code they check. The acceptance tests `tests/test_v3_*.py` are part of this: do they decide C3 to C9 as `acceptance.md` words them? Also the changed existing tests and the regenerated golden files.
6. Differences between the change and the spec, and edits outside the allowed files ("Files" in the spec; the helper `_make_population` in `tests/test_comparison.py` was allowed separately). Among others: the order of the steps for each week, the skip rule and what it remembers, what happens to a session that is cut short, the order of subscription events, the random streams.
7. Statements stronger than the numbers, and anything under "Never claim" in `AGENTS.md`. Also statements in `configs/*.md` that the code does not do.

**Data you can use:** a finished trial build, 50,000 users with generator seed 7, in `/Users/willkczy/Projects/gfn-churn-prediction/scratch/v3_trial_seed7` (`raw/` and `processed/`), read only. The v2 raw data is in `data/raw/` of your worktree.
**Seeds:** never generate sessions with seed 42 for the real users table, and do not report a churn rate for it. The real build comes later and nobody may know its result before that. Seeds 1001 and 1002 are used up. Use seed 7 or made-up users.

**Commands:** see `AGENTS.md`. `GFN_DATA_DIR=<folder>` runs the `data` tests on another build. Spark on this Mac also needs `PYSPARK_SUBMIT_ARGS="--driver-memory 4g pyspark-shell" SPARK_LOCAL_IP=127.0.0.1`. Without `GFN_DATA_DIR`, 21 `data` tests fail here because `data/processed/` holds v2.1. That is expected; whether each of them fails for the right reason is for you to judge.

**Speed:** other workers use this machine at the same time. Do not generate 50,000 users again, and run at most one Spark process at a time. Checks that do not depend on each other can run at the same time. Your own scripts should finish in about a minute, unless a reliable answer needs longer.

**You may** run anything within these limits and write throwaway scripts in `scratch/` of your worktree. **Do not** edit project files, commit or push.

**Report** each finding as:
- `file:line` and one sentence on what is wrong
- a command or script that shows it, with expected and actual result
- severity: **blocking** (a wrong result or a broken rule), **important**, or **minor**

What you suspect but could not show goes into a separate list, "Suspicions". Leave out matters of style.
End with what you checked and what you did not. **Finding nothing is a valid result.** At most 400 words, plus reproductions. Write the report to `scratch/review_report.md` in your worktree and give its absolute path.
