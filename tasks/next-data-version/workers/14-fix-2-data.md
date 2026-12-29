The owner decided the two points that were open in the data part, on 2026-12-28. This is fix round 2, **the last one** for the data part. The approved spec and C4 were changed for it (commit `440bc92` on `feature/next-data-version`).

First: `git merge --ff-only 8fad48c` on your branch. That adds two commits with corrected acceptance tests on top of your `99e17cc`.

**1. F4: a session counts as ended only if it ended before the cutoff**

> The eight quality columns use only sessions with `end_time` < cutoff. A session that ends exactly at the cutoff does not count, because a session that starts at the cutoff may have ended it.

> C4: … null exactly where no session of that week ended before the cutoff

Before, it was ≤. It concerns at least:
- `src/feature_engineering/base.py:27` (`ended_by_cutoff`; rename it if the name no longer fits) and the comments there and in `streaming_quality.py`
- `src/dataset/validate.py:291–309`
- your tests, for example `tests/test_validate.py:419` and the golden files
- `configs/temporal_conventions.md` §2, `configs/feature_spec.md` (lines 7–12 and 43–46), `configs/data_design.md:304`. State the reason in one sentence

All other features keep a session that ends at the cutoff, as before.

**2. The version label in `src/models/retraining.py`**
It takes `DATA_VERSION` from `config.py`, which is `v3` now. Give the file its own `DATA_VERSION = "v2.1-feature-fix"`, as `full_scale.py` does. Change nothing else in it. Add a test that the label belongs to the acceptance text next to it.

**The acceptance tests** are being adapted at the same time by their author, on the branch `Willkczy/v3-acceptance-tests-2`, on top of `8fad48c`. When the commit is there, merge it. Do not edit `tests/test_v3_*.py` yourself. If it is still missing when you are done, say so and report without it.

**You may edit:** the files named above, tests other than `tests/test_v3_*.py`, golden files. Nothing else. Not `src/models/comparison*.py`, not `src/evaluation/`.

**A new trial build:** the raw data of seed 7 does not change, the features do. Build features and dataset again from the raw data of `/Users/willkczy/Projects/gfn-churn-prediction/scratch/v3_trial_seed7/raw` (read-only) into a new folder in your `scratch/`. Give its absolute path; it must hold `raw/` and `processed/`.

**Done when:**
- the old and the new trial build differ only in the eight quality columns (and columns made from them), only in user-weeks with a session that ends exactly at the cutoff; give the number of sessions, user-weeks and predicted users. Population medians and splits: unchanged, or explained
- golden files: unchanged, or the difference per column explained by this rule
- `src.dataset.validate` passes on the new build with all checks
- `GFN_DATA_DIR=<new build> OMP_NUM_THREADS=1 uv run pytest -q -rs` passes with only the 3 Spark files skipped, and the Spark tests with the C10 command and the same folder pass with nothing skipped (Spark settings as before)
- a new test fails without each of the two changes; ruff passes; `models/`, `data/` and `docs/` are unchanged
- everything is committed, one commit for each of the two points

**Speed:** run independent parts of the uv suite at the same time, but Spark on its own. No `rm -rf`; new folders from `mktemp -d`.

**Report,** at most 300 words: the commits, the difference between the two builds in numbers, the path of the new build, evidence with raw output (longer output in `scratch/` with absolute paths), what you did not verify, what you noticed. A failing check is a result to report, not a failed task.
