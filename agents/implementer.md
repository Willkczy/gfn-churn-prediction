# Task template: implementer

For every task that writes: acceptance tests, code, data builds, training, documents. Fill in the parts in `<…>`, delete
what does not apply, and pass the text below the line as the spec. It must make sense to someone who knows nothing about
the conversation.

---

<One sentence: the result that must be true at the end.>

**Read first:** "Required reading" in `AGENTS.md` for what you change, `tasks/<milestone>/spec.md`, <file and section>, <file and section>.

**Change:** <what must behave differently. The result, not the steps.>

**You may edit:** <paths>. Nothing else. Not `tasks/`, not `STATUS.md`, not the acceptance tests <path>.
If the task cannot be done within these files, stop and ask.

**Done when:**
- <a command and what it must show>
- `uv run ruff check src/ tests/` passes
- `OMP_NUM_THREADS=1 uv run pytest -q -rs` passes and every skipped test is explained; the `data` tests are not skipped
- <if `src/feature_engineering/` changed: the Spark command in `AGENTS.md` passes>
- everything is committed on your branch

**Stop and ask** (`orca orchestration ask`) if:
- spec, docs and code contradict each other
- the spec leaves open something that changes the result: <known open point>
- the same step fails twice

**Do not** work around a failing check, weaken a test, change a criterion, tune for a metric, or fix things you notice on
the way. List those instead.

**Report,** at most 400 words:
1. Result in one sentence
2. Commit and changed files
3. Evidence: commands with their raw output. Longer than 30 lines: write it to `scratch/` and give the path
4. What you did not verify, and what you noticed outside the task

A failing check is a result to report, not a failed task.

---

## Variants
- **Acceptance tests (step 2).** Works from the spec, before the change exists. Replace "You may edit" with the new test
  files only, and the pytest line with: the new tests **fail** on the current code because of the behavior in the spec,
  not because of an import error or missing data; all other tests still pass.
- **Training and freeze (step 6).** No code changes. Writes to new folders only. Reports paths, checksums, val scores and
  timings. Does not get the test seed and does not score any test users.
- **Write-up (step 9).** Every number comes from a results file, which is named. "Never claim" in `AGENTS.md` applies.
