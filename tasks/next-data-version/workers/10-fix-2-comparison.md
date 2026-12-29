Both reviewers rechecked your fixes at `7ed66f8`. Everything you answered is confirmed, except four points. All were reproduced by the coordinator. This is fix round 2, **the last one** for the comparison code: if a confirmed finding is still open afterwards, the work stops and the owner decides. So prefer the simplest fix that closes the whole class, and think through every moment at which a run can stop.

Continue on your branch, on top of `7ed66f8`. Reports with the scripts:
- R1: `/Users/willkczy/orca/workspaces/gfn-churn-prediction/v3-review2-codex/scratch/recheck_1.md`, `recheck.py`
- R2: `/Users/willkczy/orca/workspaces/gfn-churn-prediction/v3-review2-fable/scratch/recheck_1.md`, `recheck.py`

| # | Finding | Reported as |
|---|---|---|
| G12 | `src/models/comparison.py:225`: the fingerprint depends on how the numbers are stored. A copy of the build with `weekly_session_count` as float64 gets another fingerprint, and its test users are scored | R1 blocking |
| G13 | `comparison.py:532, 557`: score 501 and 502, stop between the two moves, then `score` with 501 and **503** is accepted. The scores of 502 are thrown away and a third population is scored | R1 blocking, R2 minor |
| G14 | `comparison.py:302`: a run stopped after the last move, before the hidden folder is removed, is complete, but `score` refuses it and `train` trains everything again | R2 minor |
| G15 | `comparison.py:464`: for v2.1, `--holdout-seeds 1002 1001` is accepted, and the saved results file gets the same numbers in another order | R2 minor |

What G13 must guarantee: from the moment the first prediction on a new population is made, only **the same populations** can be scored in this folder, whatever happens in between. The same means the same data, not only the same seed names. A population that is refused before any prediction (wrong path, wrong version, a copy of the build) must not use up the attempt.

**You may edit:** `src/models/comparison.py`, `src/models/comparison_config.py`, `src/evaluation/comparison_report.py`, `tests/test_comparison.py`. Nothing else.

**Done when:**
- each of the four has a test through `train`, `score` or the command line that fails on `7ed66f8`
- a test stops `train` and `score` at every step of saving (before the first file, between any two moves, after the last move), and each time the same command finishes the run with the same files as a run without a stop
- for `score`, at each of these stops, another second population and the same seed name with other data are refused, and the scores already made are kept
- both reviewers' `recheck.py`, run from a copy in your `scratch/`, show the expected result for these four
- the v2.1 comparison behaves as before: it refuses to train or score again, and its report is byte-identical to `7ed66f8` with few resamples
- `models/` and `docs/` are unchanged after the suite; no test starts a real training run
- `uv run ruff check src/ tests/` passes, and `GFN_DATA_DIR=<your trial build> OMP_NUM_THREADS=1 uv run pytest -q -rs` passes with only the Spark files skipped
- everything is committed

**Speed:** run independent parts of the suite at the same time, as last time. No `rm -rf`: use new folders from `mktemp -d`, and separate commands for commits.

**Report,** at most 300 words: for each finding, the commit and the test that shows it; the commands for training, scoring and the report if they changed; evidence with raw output, longer output in `scratch/` with absolute paths; what you did not verify; what you noticed. A failing check is a result to report, not a failed task.
