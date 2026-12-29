The code generates, builds and validates data version `v3` exactly as `tasks/next-data-version/spec.md` describes it, and a trial build with generator seed 7 meets C1 to C11 of `tasks/next-data-version/acceptance.md`.

**Read first:** "Required reading" in `AGENTS.md` for data generation, features, labels and splits; `tasks/next-data-version/spec.md`, all of it; `tasks/next-data-version/acceptance.md`; the acceptance tests `tests/test_v3_*.py`. Do not read `tasks/next-data-version/log.md`.

**Change:** everything under "Details that change the result" in the spec from "Sessions" to "Paths and version", plus the descriptions in `configs/*.md`. **Not** the section "Comparison": that is a separate task that follows this one.
- `configs/*.md` describe `v3` after this change: what is generated, the predicted users, the cutoff rules, the refund rule, the new column, and the known limits listed under "Out of scope". Keep what they say about v1, v2 and v2.1 as history. Results of the real build are added later, so write none.
- Existing tests and `tests/golden/` change only where the spec changes the behavior. For the golden files, report per file and column how many values differ and why. A difference in a column that the spec does not name is a finding, not something to regenerate away.
- The churn band in `tests/test_data_invariants.py` becomes R1b (12–18% in each split).

**You may edit:** `src/data_generation/`, `src/feature_engineering/`, `src/dataset/` (`validate.py` included), `src/paths.py`, `src/models/config.py` (only `DATA_VERSION` and its comment), `configs/*.md`, `tests/golden/`, and the existing tests `test_feature_engineering.py`, `test_feature_windows.py`, `test_windows.py`, `test_validate.py`, `test_data_invariants.py`, `test_session_decay.py`. Nothing else. Not `tasks/`, not `STATUS.md`, not the acceptance tests `tests/test_v3_*.py`, not `src/models/evaluate.py`, not `docs/`, not the notebooks.
If the task cannot be done within these files, stop and ask.

**Trial build:** 50,000 users, `--scale small --seed 7`, in `scratch/trial_seed7/raw` and `scratch/trial_seed7/processed` of your worktree. Spark for the features: the Spark command of `AGENTS.md` with Java 11, running `python -m src.feature_engineering.pipeline --input-dir … --output-path …`.
**Never build or generate sessions with seed 42.** The real build comes later, and nobody may know its churn rate before that. The one exception is the smoke test (C11), which uses 2,000 users with seed 42 as the workflow file says.
Do not write to `data/` or `models/`.

**Done when:**
- C1: `uv run ruff check src/ tests/` passes, and `GFN_DATA_DIR=<trial build> OMP_NUM_THREADS=1 uv run pytest -q -rs` passes with only the Spark files skipped. The churn band test is a result (R1): if it fails, report it and change nothing
- C2: `uv run python -m src.dataset.validate --raw-dir <trial build>/raw --processed-dir <trial build>/processed` passes, with the new checks
- C3 and C10: the Spark command of `AGENTS.md` with `tests/test_v3_features_spark.py` added and `GFN_DATA_DIR=<trial build>` set passes, nothing skipped
- C4 to C9 pass as part of the above
- C11: the steps of `.github/workflows/training-smoke.yml` pass locally in a scratch folder. If only a floor is missed, report it and do not lower it
- without `GFN_DATA_DIR`, `data/processed/` still holds v2.1: list which `data` tests fail there and show that each one describes a new rule
- everything is committed on your branch, in commits that a reviewer can read one by one

**Speed:** slow commands should finish sooner, without leaving out a check. Run suites that do not depend on each other at the same time (for example uv tests and Spark tests), and long commands in the background while you do something else. But only one heavy job at a time (full generation, Spark on 50,000 users, training): the machine has 24 GB. Try things on 2,000 users with seed 7 before you build 50,000.

**Stop and ask** (`orca orchestration ask`) if:
- spec, docs and code contradict each other
- the spec leaves open something that changes the result
- an acceptance test contradicts the spec. Do not edit it
- the same step fails twice

**Do not** work around a failing check, weaken a test, change a criterion, tune for a metric, change a generator parameter that the spec does not name, or fix things you notice on the way. List those instead.

**Report,** at most 400 words:
1. Result in one sentence
2. Commits and changed files
3. A table: C1 to C11, command, result
4. Every change to an existing test or golden file, with the sentence of the spec that requires it
5. Evidence: raw output. Longer than 30 lines: write it to `scratch/` and give the absolute path. Give the absolute path of the trial build too
6. What you did not verify, and what you noticed outside the task

A failing check is a result to report, not a failed task.
