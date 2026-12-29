Two reviewers tried to refute the comparison code (`a49c9ae`). This is fix round 1 of at most 2 for it. Continue on your branch, on top of `d70870b`. Neither found a wrong verdict, or a way for test users into training or a choice. What they found are missing safeguards around a run that happens only once.

For each finding: fix the cause, or explain with evidence why it is wrong. Prefer a simple check with a clear message to new machinery. The coordinator ran the reproductions and got the same results. "R1" and "R2" are the reviewers; their reports with the scripts:
- R1: `/Users/willkczy/orca/workspaces/gfn-churn-prediction/v3-review2-codex/scratch/review_report.md`
- R2: `/Users/willkczy/orca/workspaces/gfn-churn-prediction/v3-review2-fable/scratch/review_report.md`

| # | Finding | Reported as |
|---|---|---|
| G1 | `src/models/comparison.py:439–442` "checks seed names and activity but cannot distinguish the training build from two fresh populations." Pointed at the build, both are scored, its test users included. The same population given twice passes too | R1 blocking |
| G2 | `comparison.py:388–403`, `comparison_report.py:296`: a frozen file with one seed instead of 20 and an empty list of checksums is accepted. Also not compared: `--data-dir` of the report with the data the models were trained on. (An edited weight in the file is protected by git; that is enough) | R1 blocking, R2 minor |
| G3 | `comparison.py:419–446`: two scorings at the same time both run. (After a failure before the first save the populations are scored again: accepted, the scores are the same) | R1 blocking, coordinator: minor |
| G4 | `comparison.py:443–447`: if saving the second population fails, the first file stays, and the run can neither be finished nor repeated. In the same way `train` saves models before `fit_calibration`, which can still fail | R1 important, R2 minor |
| G5 | `comparison_report.py:247, 309–333`: the report accepts raw data that does not belong to the scored users; `fill_value=0` hides it. The group analysis and the reference are then wrong without a warning | R1 blocking, R2 minor |
| G6 | `comparison.py:309, 334–335`: without `--comparison v3` and with `--output-dir`, a v3 build is trained and scored as `v2.1-feature-fix`, with the v2 waiver | R1 blocking, R2 important |
| G7 | `comparison_report.py:340, 468–478`: with the new options the v2.1 report replaces the saved results, for example with those of one population | R1 important, R2 minor |
| G8 | `comparison_report.py:439` logs the default number of resamples to MLflow, not the one used | R1 minor |
| G9 | `tests/test_comparison.py:530` calls `require_only_players` directly. "With both calls removed from `train` and `score`, all 58 tests pass." | R2 important |
| G10 | `tests/test_comparison.py:467` "cannot fail; `:427` repeats the checked function." | R2 minor |

Not part of this round:
- "Once" holds for each output folder (R2, important): accepted as it is. `--output-dir` exists to repeat a finished run, as for v2.1.
- `search_weight` stops if no weight reaches precision 0.75: accepted. It stops before anything is saved, and the plan does not say what else to do.
- `DATA_VERSION` in `src/models/retraining.py`: the owner is deciding.

**You may edit:** `src/models/comparison.py`, `src/models/comparison_config.py`, `src/evaluation/comparison_report.py`, `tests/test_comparison.py`. Nothing else.

**Done when:**
- each of G1 to G9 that you fix has a test that fails without the fix. For the safeguards inside `train`, `score` and the report, test through these functions or the command line, not the helper alone
- the correct v3 run from the command line still works from start to end on small data, and an interrupted `train` or `score` can be started again without deleting files by hand
- the v2.1 comparison behaves as before: it refuses to train or score again, and its report from the saved scores gives the numbers of `models/comparison_v2_1_results.json`. If you changed nothing that computes numbers, a run with few resamples against the code of `a49c9ae` is enough
- `models/` and `docs/` are unchanged after the suite; no test starts a real training run
- `uv run ruff check src/ tests/` passes, and `GFN_DATA_DIR=<your trial build> OMP_NUM_THREADS=1 uv run pytest -q -rs` passes with only the Spark files skipped
- everything is committed, one commit for each finding or group of findings

**Speed:** run independent suites at the same time. At most one heavy job from you at a time; a reviewer is still working on this machine.

**Report,** at most 400 words: for each finding, fixed (commit, and the test that shows it) or why not; the final commands for training, scoring and the report if they changed; evidence with raw output, longer output in `scratch/` with absolute paths; what you did not verify; what you noticed. A failing check is a result to report, not a failed task.
