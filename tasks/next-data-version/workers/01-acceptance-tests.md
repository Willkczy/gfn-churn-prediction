There is a set of acceptance tests for the new data version `v3`, written from the spec before the change exists, and each of them fails on the current code because the behavior in the spec is missing.

**Read first:** "Required reading" in `AGENTS.md` for data generation, features, labels and splits; `tasks/next-data-version/spec.md`, all of it; `tasks/next-data-version/acceptance.md`, C2 to C10. Do not read `tasks/next-data-version/log.md`.

**Change:** new test files that decide C3 to C9 of `acceptance.md`. Work from the spec, not from how the current code does it. Another worker implements the change afterwards and may not edit your tests, so test results (tables, files, printed refusals), not private function names that do not exist yet.

What the tests must cover:
- **C3, cutoff (Spark).** All the changes the criterion lists, in all three event tables, one test per kind of change, so that a failure says what leaks. On a population that you generate in the test, large enough for at least 100 sessions running across the cutoff and 20 payments made before it and refunded on or after it; assert these minimums. If a build is given (see below), also on a fixed sample of its users. The comparison is bit for bit.
- **C4 to C8, on a build.** Read the folder through `RAW_DIR` and `PROCESSED_DIR` of `src/paths.py`, mark the tests `data`, and skip them with a reason if there is no data. The spec adds the variable `GFN_DATA_DIR` there. Until then they run on v2.1 and must fail there. Compute the expected values with your own code, without the project's feature, label or validator code.
- **C5 to C8, without a build.** The same rules on a small population that you generate in the test, so that they also run where no data exists.
- **C9.** It must still work after `data/raw` has been replaced by `v3`. So put what is needed of v2 into the test file as constants (checksums of the content, hot-week multipliers), and show in the report how you computed them from the current `data/raw`.
- **Edge cases of the spec:** a session that ends exactly at the cutoff; a week with sessions of which none has ended; a refund on the cutoff day; an upgrade on the last day; a renewal on the day of an upgrade; an event on the day of a cancel; a user whose only sessions start exactly at 2024-02-12 00:00, just before it, or exactly at the cutoff.
- **Also:** raw payments without `refund_date` are refused; `GFN_DATA_DIR` replaces `data/`, and without it nothing changes; `--split-from` with other users is refused.

**You may edit:** new files `tests/test_v3_*.py`. Nothing else. Not `tasks/`, not `STATUS.md`, not `src/`, not existing tests or `tests/golden/`. If the task cannot be done within these files, stop and ask.
Keep the Spark tests in a file of their own that skips itself when Spark is missing, as `tests/test_feature_windows.py` does.

**Done when:**
- every new test fails on the current code because of the behavior in the spec, not because of an import error, a missing column that crashes the test, or missing data. Where a rule already holds today (parts of C9, for example), the test passes; list these with the reason
- each test would pass for a correct implementation. Show this at least for the rules where you can build a small correct input by hand
- `uv run ruff check src/ tests/` passes
- `OMP_NUM_THREADS=1 uv run pytest -q -rs`: all tests that existed before still pass, the existing `data` tests are not skipped, every skipped test is explained
- the Spark command in `AGENTS.md`, with your Spark file added, runs: old tests pass, new ones fail for the right reason
- everything is committed on your branch

**Speed:** the new tests that run without Spark take about a minute together. Share generated populations between tests. Start test runs that do not depend on each other at the same time (for example the uv suite and the Spark suite), but only one heavy job at a time: no full 50,000-user generation. Never leave out a check to save time.

**Seeds:** generated populations use seed 7, except where C9 needs seed 42 (users, catalog, payments, hot weeks, decay profiles only). Do not generate sessions with seed 42, and do not report a churn rate for it.

**Stop and ask** (`orca orchestration ask`) if:
- spec, docs and code contradict each other
- a criterion cannot be tested as written, or a correct implementation could fail it. Above all C6 (d), where the threshold of 1.20 comes from an approximation, and C9, which assumes that the random draws of the payments keep their order
- the spec leaves open something that changes the result
- the same step fails twice

**Do not** work around a failing check, weaken a test, change a criterion, or fix things you notice on the way. List those instead.

**Report,** at most 400 words:
1. Result in one sentence
2. Commit and changed files
3. A table: criterion, tests, how they fail today, in a few words
4. Evidence: commands with their raw output. Longer than 30 lines: write it to `scratch/` and give the absolute path
5. What you did not verify, and what you noticed outside the task

A failing check is a result to report, not a failed task.
