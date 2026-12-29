Your data part is accepted for review: scope, protected files and evidence are in order. Two reviewers are reading commit `6cf1e76` now. Their findings come to you later as a separate message. Meanwhile, here is the second task. Continue on your branch.

**Result:** the comparison code can train the five models on a `v3` build with 20 seeds, freeze them, score them once on two populations given on the command line, and write the report. The v2.1 comparison stays exactly as it is.

**Read first:** the section "Comparison" and "Seeds" in `tasks/next-data-version/spec.md`; R2 to R5 in `tasks/next-data-version/acceptance.md`; `docs/model_comparison_plan.md`.

**Change:**
- Settings of `v3` next to those of v2.1, not instead of them: seeds 42 and 0 to 18, prefix `comparison_v3`, frozen file `docs/model_comparison_v3_frozen.json`, results `models/comparison_v3_results.json`.
- On the command line one can choose the comparison, the folder of the dataset, the folder of the populations and their generator seeds. The populations are not in the code: the owner picks them after the freeze. Scoring refuses the seeds 7, 42, 1001 and 1002 for `v3`.
- What is called today without new options does the same as today: v2.1, which refuses to train or score again.
- Training takes only the train and val files of the `v3` build. Nothing opens its test files.
- Everything that depends on the number of users or seeds follows the data: the predicted users of a population are fewer than 50,000, and there are 20 seeds.
- The report adds what R2 to R5 ask for: ROC-AUC of model A as the mean over the seeds for each population, with the band 0.85–0.93 and "met" only if both are inside; the 95% range of LSTM minus XGBoost on weekly values in PR-AUC, "separated" only if it excludes 0 on the same side in both; the score without a model, "fewest sessions in weeks 7–8", as a reference that the rule never recommends. Rule, margin, resamples and measures stay as in the plan.
- **Labels.** `DATA_VERSION` is now `v3`, so the v2.1 comparison must carry its own `v2.1-feature-fix`, also when its saved results are logged again. The waiver text of v2 (`DATA_ACCEPTANCE`) belongs to v2.1 only. For `v3` the frozen file says that the AUC band is measured at scoring (R2), and the results say whether it was met.
- `src/models/retraining.py` imports `PREFIX` and `COMPARISON_SEEDS` from `comparison_config.py` and must keep getting the v2.1 values. You may not edit it. That it logs `DATA_VERSION` itself is known and is being decided.

**You may edit:** `src/models/comparison.py`, `src/models/comparison_config.py`, `src/evaluation/comparison_report.py`, `tests/test_comparison.py`. Nothing else. Not `src/models/evaluate.py`, not `docs/`, not the files in `models/`, not the acceptance tests, not `tasks/`.

**Done when:**
- tests show, on small made-up data: training, freezing, scoring and reporting of the `v3` comparison from the command line; the refusal to train twice, to score twice and to use a forbidden seed; that the test files of the build are not needed (leave them out in the test); the verdicts of R2 and R4 in both directions; the reference without a model
- **no test starts a real training run**, not even when `docs/model_comparison_v3_frozen.json` does not exist, as now. Show it: `models/` and `docs/` are unchanged after the suite
- the v2.1 report from the saved scores gives the same numbers as `models/comparison_v2_1_results.json`. Write it to a scratch folder and compare. If it takes longer than a few minutes, run it in the background while you do the rest
- `uv run ruff check src/ tests/` passes, and `GFN_DATA_DIR=<your trial build> OMP_NUM_THREADS=1 uv run pytest -q -rs` passes with only the Spark files skipped
- everything is committed on your branch

**Do not** train on the trial build with all seeds, and do not report scores of the test users of any build. A short run on small data is enough.

**Speed:** run independent suites at the same time. The reviewers use the machine too: at most one heavy job from you at a time. Never leave out a check to save time.

**Stop and ask** (`orca orchestration ask`) if spec, plan and code contradict each other, if the spec leaves open something that changes the result, or if the same step fails twice.

**Report,** at most 400 words:
1. Result in one sentence
2. Commits and changed files
3. The exact commands for training, scoring both populations and the report, with absolute or placeholder paths, as they will be used in steps 6 and 7. Also how long you expect training and the report to take, only if you measured something that supports it
4. Evidence with raw output. Longer than 30 lines: a file in `scratch/` with its absolute path
5. What you did not verify, and what you noticed outside the task

A failing check is a result to report, not a failed task.
