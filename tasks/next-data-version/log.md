# Next data version: log

*Coordinator only. Reviewers do not read this file.*

- Branch: `feature/next-data-version`, from `develop` at `0f72681`
- Approval commit of spec and acceptance criteria: `22ec577` (2026-12-28)
- Commit of the accepted acceptance tests (step 2): `3d50b0c` (accepted on 2026-12-28)
- Checksums of `data/raw`, `data/processed` and `models` before the milestone, for C12: `scratch/v3_checks/checksums_before.txt`
  in the primary checkout, 488 files, SHA-256 of the list `edb7427e…`
- Orca Run: `run_5d7fdbc5daf7`

## Models of the workers
Set by the owner on 2026-12-28. Passed to `worker-start` with `--model` and `--effort`.

| Role | Agent | Model | Effort |
|---|---|---|---|
| Acceptance tests (step 2), implementation and fixes (steps 3, 5) | claude | `claude-opus-5-6` | high |
| Reviewer 1 (step 4), recompute (step 8) | codex | `gpt-6.3-astra` | medium |
| Reviewer 2 (step 4) | claude | `claude-fable-5-2` | high |
| Data build, training, freeze (step 6) | claude | `claude-sonnet-5-6` | medium |
| Write-up (step 9) | claude | `claude-opus-5-6` | medium |

The reviewer of the claims in step 9 is not in the owner's list. Proposed to the owner with the spec: codex with the settings
of reviewer 1.

`src/dataset/validate.py` is on the list of protected files in `agents/coordinator.md`. The spec allows changes to it, so it is
left out of that check in this milestone.

## Owner's decisions
| Date | Question | Decision |
|---|---|---|
| 2026-12-28 | Order: next data version before M10, or M10 first with the known leak | Next data version first: the owner started this milestone |
| 2026-12-28 | Models and effort of the workers | See the table above |
| 2026-12-28 | Who is predicted | Only users with at least one session starting in weeks 7–8 (the last two weeks before the cutoff) |
| 2026-12-28 | AUC band | Same band as v2, 0.85–0.93 for XGBoost, on the new test users. No tuning of the difficulty; a miss is a miss |
| 2026-12-28 | Models | The same five models and the same recommendation rule, 20 seeds each, two new populations |
| 2026-12-28 | Problems found on 2026-12-28 that were not in `STATUS.md` | Fix all three: events dated after a cancel, overlapping sessions, refunds without a date |
| 2026-12-28 | `spec.md` and `acceptance.md` | Approved as written, with the commit and the start of the acceptance-test worker |

## Tasks
| # | Task | Agent | Dispatch | Result | Next step and why |
|---|---|---|---|---|---|
| 1 | Acceptance tests (step 2), `workers/01-acceptance-tests.md`, worktree `v3-acceptance-tests`, from `496e04b` | claude, `claude-opus-5-6`, high | `ctx_0696e3aff616` (task `task_cf2c0ac07b64`) | Succeeded, `3d50b0c`. 45 uv and 26 Spark tests fail on the current code, all by assertion and all in the new files; the old 261 + 10 pass. A throwaway implementation passes; 21 of 22 planted bugs are caught | Accepted. Scope clean, criteria unchanged. Next: implementation of data and features |
| 2 | Data, features, dataset, validator (step 3, first task), `workers/02-data-and-features.md`, worktree `v3-implementation`, from `f4941bf` | claude, `claude-opus-5-6`, high | `ctx_3755708b255a` (task `task_ade5a702f726`) | running since 2026-12-28 | Then: two reviewers on this commit, and the comparison code (second task) to the same implementer |

### Questions of workers
| Task | Question | Answer, and where it follows from |
|---|---|---|
| 2 | Three existing tests in `test_session_decay.py` generate sessions with seed 42 for 20–200 made-up users. The brief forbids seed 42. Change them to seed 7? | No, they stay and are allowed. The spec ("Seeds") forbids building the `v3` dataset with seed 42 early; made-up users say nothing about its churn rate. The brief was worded too broadly. Answered by the coordinator |
| 2 | The helper `_make_population` in `tests/test_comparison.py` gives all observation sessions to one user, so nobody is predicted and 17 tests stop with an error (also in `test_retraining.py`). The file belongs to the second task. Change the helper now? | Yes, only the helper, in its own commit, no assertion changed. The spec allows the file in step 3; only the coordinator's division into two tasks put it later. For the scope check of task 2, `tests/test_comparison.py` is therefore an allowed file. Answered by the coordinator |
| 2 | Spark on 50,000 users failed twice on this Mac: 1 GB driver memory is too little, then Spark could not reach itself over the Wi-Fi address. Run it with 4 GB and `SPARK_LOCAL_IP=127.0.0.1`? | Yes. Settings of the machine, not of the features; 4 GB is the value in `docs/full_scale_run.md`. Answered by the coordinator |

**For every Spark run on 50,000 users on this Mac (step 6 and the two populations):**
`PYSPARK_SUBMIT_ARGS="--driver-memory 4g pyspark-shell" SPARK_LOCAL_IP=127.0.0.1`

### Notes on the acceptance tests
- The missed planted bug (5 minutes between starts not checked across a week boundary) is too rare in a small population. Only
  C6 (b) on a build of 50,000 users can show it, so it has to run on the trial build.
- C8 (45–55%) is meant for 50,000 users. A build of 2,000 has about 160 such users and can miss it by chance (56% once).
- C6 (d): a correct generator gives about 1.32–1.37 according to the test author, less than the approximation in `acceptance.md`.
  The threshold of 1.20 stays.

## Findings
| # | Found by | Finding | Severity | Confirmed? | Fixed in |
|---|---|---|---|---|---|

## Freeze
- Commit: `<hash>`; model checksums: `<file>`
- Test seed, picked by the owner after the freeze: `<seed>`, on YYYY-MM-DD

## Was it worth it?
Fix rounds: · Findings confirmed / rejected: · Found only by one reviewer: · Errors found after the merge:
