Try to refute this change. Assume it contains an error and look for it.

**Target:** the diff `git diff 6cf1e76...a49c9ae`: the model comparison on data version `v3`, next to the finished one on v2.1. Your worktree is at that state. The data part before `6cf1e76` is reviewed by others; use it, do not review it.
**Measure it against:** `tasks/next-data-version/spec.md`, sections "Comparison", "Seeds" and "Files"; `tasks/next-data-version/acceptance.md`, R2 to R5 and "If a result misses its band"; `docs/model_comparison_plan.md`.
**Do not read** `tasks/next-data-version/log.md` or `tasks/next-data-version/workers/`. They contain the author's reasoning.

**Look for, in this order:**
1. Test users reaching training or any choice: the test split of the `v3` build, the populations, thresholds, ensemble weights, calibration, scaling, early stopping. Also: what is read from `weekly_features.parquet`, which holds all users.
2. Ways to train, freeze or score twice, or to change something after the freeze without being stopped. Also half-finished runs: what happens if scoring or saving stops in the middle?
3. The verdicts: R2 (both populations, mean of the seeds, band), R4 (same side in both), the recommendation rule with 20 seeds, the resampling of users and seeds for populations with fewer than 50,000 users, the reference without a model (its direction, ties, that it is never recommended).
4. Numbers that are still fixed to 5 seeds, 50,000 users or the old populations, in code, tests, printed text or MLflow logs.
5. Anything that changes the v2.1 comparison: its settings, refusals, results or labels. Labels that would call v3 data v2.1 or the other way round, and any use of the v2 waiver for v3.
6. Tests that cannot fail, that repeat the code they check, or that could start a real training run or write into `models/` or `docs/`.
7. Differences from spec and plan, edits outside the four allowed files, statements stronger than the numbers, and anything under "Never claim" in `AGENTS.md`.

**Data you can use, read only:** a trial build with generator seed 7 in `/Users/willkczy/Projects/gfn-churn-prediction/scratch/v3_trial_seed7` (`raw/`, `processed/`); the saved v2.1 models and predictions in `models/` of your worktree. For whole runs, use small made-up data and few seeds, as `tests/test_comparison.py` does.
**Seeds:** never generate sessions with seed 42 for the real users table. Do not generate populations with 1001 or 1002. Do not choose or suggest seeds for the new populations; that is the owner's.
**Do not write** to `models/` or `docs/`, not even in your worktree. Use `--output-dir` in `scratch/`.

**Commands:** see `AGENTS.md`. `OMP_NUM_THREADS=1` is needed for training and tests.
**Speed:** other workers use this machine at the same time. No full training with 20 seeds on 50,000 users and no report with 10,000 resamples on full populations. Checks that do not depend on each other can run at the same time. Your own scripts should finish in about a minute, unless a reliable answer needs longer.

**You may** run anything within these limits and write throwaway scripts in `scratch/` of your worktree. **Do not** edit project files, commit or push.

**Report** each finding as:
- `file:line` and one sentence on what is wrong
- a command or script that shows it, with expected and actual result
- severity: **blocking** (a wrong result or a broken rule), **important**, or **minor**

What you suspect but could not show goes into a separate list, "Suspicions". Leave out matters of style.
End with what you checked and what you did not. **Finding nothing is a valid result.** At most 400 words, plus reproductions. Write the report to `scratch/review_report.md` in your worktree and give its absolute path.
