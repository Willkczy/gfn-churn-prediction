# Next data version: log

*Coordinator only. Reviewers do not read this file.*

- Branch: `feature/next-data-version`, from `develop` at `0f72681`
- Approval commit of spec and acceptance criteria: `22ec577` (2026-12-28). Changed once by the owner: `440bc92` (2026-12-28, F4).
  **Compare with `440bc92` to check that the criteria are unchanged**
- Commit of the accepted acceptance tests (step 2): `3d50b0c` (accepted on 2026-12-28), corrected in `860507a`, `8fad48c` (F2, F7)
  and `ac419a8` (F4), `94a5a37` (rounding in one C9 check). **Compare with `94a5a37`**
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
| 2026-12-28 | F4: does a session that ends exactly at the cutoff count as ended? | No, only sessions that ended before it. Spec, C4 and its test change, before the real build and any training on it |
| 2026-12-28 | Version label in `src/models/retraining.py` | Its own label, `v2.1-feature-fix`. Nothing else in the file changes |
| 2026-12-28 | G16, open after both fix rounds of the comparison code | Accepted as a known gap. `src.dataset.validate` must pass on both populations directly before `score` |
| 2026-12-29 | The seeds of the two test populations, asked after the freeze | "just choose for me". The coordinator did not pick them by hand but by a rule, see "Test seeds": **8773 and 7778** |
| 2026-12-29 | R2 missed: is `v3` used all the same? | **Yes, with the miss recorded.** The miss is waived, which is not a pass. Start the write-up |

## Tasks
| # | Task | Agent | Dispatch | Result | Next step and why |
|---|---|---|---|---|---|
| 1 | Acceptance tests (step 2), `workers/01-acceptance-tests.md`, worktree `v3-acceptance-tests`, from `496e04b` | claude, `claude-opus-5-6`, high | `ctx_0696e3aff616` (task `task_cf2c0ac07b64`) | Succeeded, `3d50b0c`. 45 uv and 26 Spark tests fail on the current code, all by assertion and all in the new files; the old 261 + 10 pass. A throwaway implementation passes; 21 of 22 planted bugs are caught | Accepted. Scope clean, criteria unchanged. Next: implementation of data and features |
| 2 | Data, features, dataset, validator (step 3, first task), `workers/02-data-and-features.md`, worktree `v3-implementation`, from `f4941bf` | claude, `claude-opus-5-6`, high | `ctx_3755708b255a` (task `task_ade5a702f726`) | Succeeded, `518396b..6cf1e76` (9 commits). On the trial build (seed 7): 366 uv tests pass with only the 3 Spark files skipped, 75 Spark tests, 32 of 32 validator checks, smoke test with unchanged floors. C6 (d) 1.35 / 1.35 / 1.34, C8 51.0%. On v2.1, 21 `data` tests fail, all on new rules. Golden files differ only in the 8 quality columns (and `crash_exit_ratio_last`) and in the users | Scope clean, acceptance tests and criteria unchanged, primary checkout unchanged. Review started; not merged before that |
| 3a | Review 1 of the data part (step 4), `workers/03-review-data.md`, worktree `v3-review-codex`, at `6cf1e76` | codex, `gpt-6.3-astra`, medium | `ctx_3e0e7df2cc8b` (task `task_816a72515bf8`) | Six findings, F1–F6, all reproduced by the coordinator. Not run by the reviewer: Spark, full suite, C9 | One list together with review 2: task 6 |
| 3b | Review 2 of the data part, same brief, worktree `v3-review-fable`, at `6cf1e76` | claude, `claude-fable-5-2`, high | `ctx_b41f8c0de8aa` (task `task_d5482ab95557`) | Nothing blocking: one important (F4), five minor. Ran C1, C2, C10 and the smoke steps again (all pass), recomputed 21 features and the splits from the raw data (equal), traced the generator | Task 6 |
| 4 | Comparison code (step 3, second task), `workers/04-comparison-code.md`, sent to the implementer of task 2 | claude, `claude-opus-5-6`, high | `ctx_15518f622fe6` (task `task_460ed7cec1b0`), follow-up of `ctx_3755708b255a` | Succeeded, `a49c9ae`. 408 uv tests pass, only the 3 Spark files skipped. The v2.1 report gives the saved numbers (1,419 values, largest difference 1.4e-15). No test trains for real, shown by breaking the refusals | Scope clean. Reviewed in 5a and 5b |
| 5a | Review 1 of the comparison code (step 4), `workers/05-review-comparison.md`, worktree `v3-review2-codex`, at `a49c9ae` | codex, `gpt-6.3-astra`, medium | `ctx_90d069afb10b` (task `task_fca52f148e09`) | Eight findings, G1–G8, all reproduced by the coordinator with the reviewer's scripts. No error in a verdict, the rule or the resampling | Task 8, one list with 5b |
| 5b | Review 2 of the comparison code, same brief, worktree `v3-review2-fable`, at `a49c9ae` | claude, `claude-fable-5-2`, high | `ctx_c4d27172fc1a` (task `task_2921f7f80795`) | Nothing blocking: no way for test users into training or a choice, no wrong verdict. Three important, five minor; most are the same as in 5a | Task 8, one list with 5a |
| 6 | **Fix round 1 of the data part** (step 5), `workers/06-fix-1-data.md`: F1, F2 (validator only), F3, F5, F6, F7 | the implementer | `ctx_0ddcd2ff50b7` (task `task_e2b80ccd50a5`) | Succeeded, `9e9a992..d70870b` (5 commits). All six fixed. 437 uv and 75 Spark tests pass, only the 3 Spark files skipped in uv; the new tests fail on the old code; the trial build is valid without a rebuild and its payments and events are unchanged | Scope clean. Recheck in 7a and 7b |
| 7a | Recheck of review 1 (F1, F2, F3, F5, F6), `workers/07-recheck-1-data.md`, at `d70870b` | the reviewer of 3a | `ctx_f98f5bc85df9` (task `task_ba32f6229048`) | F1, F3, F5, F6 and the validator part of F2 hold, also in variations. C7 in the acceptance tests still accepts an event without a date | Known; for the author of the acceptance tests, see below |
| 7b | Recheck of review 2 (F1, F7), same brief, at `d70870b` | the reviewer of 3b | `ctx_80e020cb6f81` (task `task_1d01ea49655a`) | F1 and F7 fixed, also in variations. Rest of F7: the Spark acceptance tests also skip with exit 0 on a mistyped folder | For the author of the acceptance tests. **Data part: no confirmed finding open except these test changes and F4** |
| 8 | **Fix round 1 of the comparison code** (step 5), `workers/08-fix-1-comparison.md`: G1–G10 | the implementer | `ctx_8650384f5b9f` (task `task_a6e9e41f4aa3`) | Succeeded, `33af59c`, `29d58ea`, `7ed66f8`. G1–G10 fixed. 467 uv tests pass, only the 3 Spark files skipped. Each of 17 safeguards removed makes a test fail; the v2.1 report is byte-identical to `a49c9ae` (500 resamples); at full size, wrong data is refused and nothing is scored. The commands stay the same | Scope clean. One permission prompt (`rm -rf` of the worker's own temporary folder) was denied by the coordinator with another way to do it. Recheck in 9a and 9b |
| 9a | Recheck of review 5a, `workers/09-recheck-1-comparison.md`, at `7ed66f8` | the reviewer of 5a | `ctx_a90ba843fc0a` (task `task_3f1b42791f97`) | G2–G8 fixed, also in variations. G1 not fully (G12), and one new finding caused by the fix of G4 (G13) | Task 10, one list with 9b |
| 9b | Recheck of review 5b, same brief, at `7ed66f8` | the reviewer of 5b | `ctx_020cdd188cc2` (task `task_5dcc57b283c1`) | All findings fixed or accepted, also in variations. The saved v2.1 files and the seed-7 trial build pass every new check. Three minor remainders caused by the fixes: G13 (found by both), G14, G15 | Task 10 |
| 10 | **Fix round 2, the last one, of the comparison code** (step 5), `workers/10-fix-2-comparison.md`: G12–G15 | the implementer | `ctx_aaf0e1d21af4` (task `task_9c8b7e9bebeb`) | Succeeded, `0e3ece9`, `99e17cc`. G12–G15 fixed: the populations and a fingerprint of their data are written down before the first prediction, and each file is renamed into place. 504 uv tests pass, only the 3 Spark files skipped; 25 safeguards removed one at a time are all caught; the v2.1 report is byte-identical. Unasked: `score` checks the features before it writes the record, the report checks both raw folders first | Scope clean. The coordinator repeated the 125 comparison tests. Recheck in 11a and 11b |
| 11a | Last recheck of review 5a, `workers/11-recheck-2-comparison.md`, at `99e17cc` | the reviewer of 5a | `ctx_cbe4f3dac360` (task `task_8bfa0cbb760d`) | G12 and G13 fixed, also in variations; correct runs recover after a stop at any rename. One new finding caused by the fix: G16 | G16: accepted by the owner |
| 11b | Last recheck of review 5b, same brief, at `99e17cc` | the reviewer of 5b | `ctx_46ce4a08ca5c` (task `task_92d96dd50b8b`) | G13–G15 fixed; `train` and `score` finish with the same command after a stop at every moment tried, also by SIGKILL. One new finding, the same as G16, rated minor | **Both fix rounds are used up. Only G16 was open; accepted by the owner. Comparison code done** |
| 12 | Corrections to the acceptance tests, `workers/12-acceptance-tests-2.md`: F2 and F7, on top of `99e17cc`. Without F4 | the author of the acceptance tests | `ctx_eeba909afd8c` (task `task_68127782d37a`) | Succeeded, `860507a` (F2), `8fad48c` (F7), on branch `Willkczy/v3-acceptance-tests-2`. The same weakness closed in the checks for C4, C6 and C8. The implementation passes: 513 uv tests, only the 3 Spark files skipped; 77 Spark tests, none skipped | **Accepted.** Only the four acceptance-test files changed, no criterion. The coordinator repeated 94 acceptance tests and the mistyped folder (exit 2). **The next change to the code goes on top of `8fad48c`** |
| 13 | Acceptance tests for F4, `workers/13-acceptance-tests-3.md`, on top of `8fad48c` | the author of the acceptance tests | `ctx_935a00c2f89a` (task `task_a3f2ec02be91`) | Succeeded, `ac419a8`. On the code of `8fad48c`, 3 Spark tests and C4 fail by assertion; C4 in 19 user-weeks, exactly the 19 sessions that end at the cutoff. With `<` in a copy of the feature code they pass | **Accepted.** Two acceptance-test files changed. Noted by the author: C3 as written covers only sessions running *across* the cutoff; one that ends exactly at it is covered by C4 and a new test by hand. C3 stays as approved |
| 14 | **Fix round 2, the last one, of the data part** (step 5), `workers/14-fix-2-data.md`: F4 and the label of F8, new trial build | the implementer | `ctx_be7b35ee9e29` (task `task_487a41a67b2e`) | Succeeded, `b9137ec` (rule), `05dc0fa` (label), `a1f2a9e` (merge of `ac419a8`). 516 uv tests, only the 3 Spark files skipped; 81 Spark tests, none skipped; validator 32 of 32. The new trial build differs from the old one in exactly the 19 user-weeks with a session that ends at the cutoff, only in the quality columns; all 19 users are predicted (13 train, 5 val, 1 test) | Scope clean, comparison code and acceptance tests untouched. The coordinator repeated the comparison of the builds, the validator and 170 tests. Recheck in 15a and 15b |
| 15a | Last recheck of the data part, `workers/15-recheck-2-data.md`, at `a1f2a9e` | the reviewer of review 1 (codex) | `ctx_7fb2fa1ad7b5` (task `task_bc7cabd7bb7d`) | F4 and the label of F8 fixed. The eight columns recalculated for 200,000 user-weeks agree. No way found for a session after the cutoff to change a feature. Remark: all users share one random stream, so removing one user's later session *before* the generation changes other users' sessions. That is another population, not a leak | Nothing open from review 1 |
| 15b | The same brief | the reviewer of review 2 (claude) | `ctx_01f486f97915` (task `task_1f2d440dc333`) | F4 and the label fixed. Own recalculation equals the new build in all 200,000 user-weeks. Later sessions change only `end_time` and `total_frame_drops` of sessions that end at or after the cutoff either way. The old wording of the spec on the branch is gone with the merge | **No confirmed finding open except G16, which the owner accepted. Steps 4 and 5 done.** Merged as `34ab289`; the code is identical to the reviewed `a1f2a9e`, the criteria to `440bc92`, the 488 files of C12 are unchanged |
| 16 | **The real build** (step 6, first half), `workers/16-build.md`, worktree `v3-build`, from `2ebff1a`: seed 42, checks C1–C11 and R1. No training | claude, `claude-sonnet-5-6`, medium | `ctx_f703d852887a` (task `task_d2d264059943`) | Succeeded. C1–C11 pass: 516 uv tests, only the 3 Spark files skipped; 81 Spark tests, none skipped; validator 32 of 32; smoke test with unchanged floors. **R1a 13.56%** (6,779 of 50,000), **R1b train 13.12%** (4,463 of 34,009), **val 13.12%** (956 of 7,287), **test 13.14%** (958 of 7,290). SHA-256 of `checksums.txt`: `ba8a8bd2…` | **R1 met.** Counted again by the coordinator with own code from the raw data: same numbers; 80 tests and the validator repeated; seed 42 is in the log of the generation. Training and freeze by the same worker, task 17 |
| 17 | **Training and freeze** (step 6, second half), `workers/17-train-freeze.md` | the worker of task 16 | `ctx_d91ae59747bd` (task `task_1262c2b09237`) | Succeeded, one training run of 108 s. **Freeze commit `7579a8f`**, merged as `6d5fabc`. 81 listed files (4 models with 20 seeds, scaler) and the val predictions. Mean val ROC-AUC: logreg 0.947, XGBoost 0.957, XGBoost weekly 0.957, LSTM 0.957, ensemble 0.958 | Checked by the coordinator: 20 seeds, all 81 checksums, no claim about the AUC band. Models copied to `models/comparison_v3_*` of the primary checkout and compared (`scratch/v3_checks/models_v3.sha256`). C12: the 488 earlier files are unchanged. **Step 6 done. Next: the owner picks the two test seeds** |
| – | **Scored once** (step 7), on 2026-12-29 at 01:43 | coordinator | – | Populations 8773 (47,607 predicted users) and 7778 (47,596). Before that: the seeds checked in the logs, `src.dataset.validate` 32 of 32 on both (G16), all model files unchanged. One run, 48 s, no interruption | Report with 10,000 resamples, then recompute, task 18 |
| 18 | Recompute (step 8), `workers/18-recompute.md`, worktree `v3-recompute` | codex, `gpt-6.3-astra`, medium | `ctx_4f501e586c58` (task `task_f58ef5281ab3`) | **All numbers reproduced** with own code from the raw sessions and the saved scores: users, labels, ensemble scores, 25 means per population, all ranges (3,072 own draws, largest difference 0.0015, allowed 0.004), group analysis and references. R2 missed, R3 LSTM and XGBoost, R4 not separated. Not checked: training, the fit of the calibration, the splits, how the scores were made | Step 8 done. The write-up waits for the owner's decision about R2 |
| 19 | **Write-up** (step 9), `workers/19-write-up.md`, worktree `v3-writeup`, from `f82d2f3` | claude, `claude-opus-5-6`, medium | `ctx_45459d99a41d` (task `task_70ec91aa988c`) | Succeeded, `14c5669`, `fdbf4eb`, `f80573c`, `876e1bc`, seven Markdown files. 86 numbers compared by script. "Never claim": one row limited to `v2`/`v2.1`, four added, none removed; **the owner has to approve them**. Remark: in ROC-AUC, a secondary measure, the LSTM is ahead of XGBoost on weekly values on both populations | Scope clean. Review of the claims in task 20 |
| 20 | Review of the claims (step 9), `workers/20-review-claims.md`, worktree `v3-review-claims`, at `876e1bc` | codex, `gpt-6.3-astra`, medium (as proposed to the owner with the spec) | `ctx_654ab3e7bbd4` (task `task_f0f17aab13d7`) | Nothing blocking, no result number wrong, the miss of R2 stated everywhere. Five important points, among them: the "Never claim" row about future information was weakened for `v3`; "78% of all churners" holds only for the predicted ones (all: 74.5% and 75.2%); sentences about the signal in about_to_churn say more than the numbers. Six minor ones | The coordinator counted the shares and the AFK sessions again: right. All sent to the writer, task 21 |
| 21 | Corrections of the write-up, `workers/21-fix-claims.md` | the writer of task 19 | `ctx_ae59797ce78b` (task `task_6c0b4e8a7a17`) | Succeeded, `3a44dde..c3f842f`. All 11 points corrected. "Never claim": the general row about future information is back with a longer reason, four rows added, none removed. The corrected Spark command ran on `v3`: 81 passed | Only the six named Markdown files changed. Recheck in task 22 |
| 22 | Recheck of the claims, `workers/22-recheck-claims.md`, at `c3f842f` | the reviewer of task 20 | `ctx_634573265472` (task `task_437581071dae`) | All findings corrected. One minor slip from the correction: the reproduction commands rebuild the data in one folder and read another | Sent to the writer as a short message, checked by the coordinator. Then merge and PR |
| 23 | One path in the reproduction commands | the writer of task 19 | `ctx_912592423405` (task `task_7643abd357a5`) | Succeeded, `ab5b15e` | Options checked by the coordinator. Merged as `9aff9a1` |
| – | **Final check of the merged state** `9aff9a1` | coordinator | – | ruff; 516 uv tests on `scratch/v3`, only the 3 Spark files skipped; 81 Spark tests, none skipped; validator 32 of 32; `data/`, `models/` and `docs/` unchanged by the tests; the 488 files of C12 unchanged. Output in `scratch/v3_checks/final/` | PR to `develop`. The owner merges |
| – | **PR #17** opened on 2026-12-29 | coordinator | – | The checks on GitHub fail: 1 of 460 tests, `test_c9_decay_profiles_are_the_ones_of_v2`. Not the data: the Mac rounds `low + range * random` once, GitHub's processor twice. Calculated in two steps here, the checksum is exactly GitHub's; 392 of 7,429 values differ by at most 5.6e-17 (`scratch/v3_checks/final/ci_rounding.py`) | Task 24 |
| 24 | Make this test independent of the rounding, `workers/24-ci-rounding.md` | the author of the acceptance tests | `ctx_c7702a108649` (task `task_4ce9c375c624`) | Succeeded, `94a5a37`. `decay_floor` is rounded to 12 digits before the checksum; the expected value comes from the v2 code. Passes with both ways of rounding, fails for a change of 1e-6, another onset week or a missing user | **Accepted.** One test file changed, C9 not. The coordinator had calculated the same value. Merged and pushed |
| – | **Merged and cleaned up** | main session, on the owner's instruction | – | PR #17 merged as `93a5047`, checks on `develop` passed. The ten worktrees of the milestone are removed, their branches are kept. Seven went by hand before the tool of PR #18 existed, the last three with it | Backup of the small files that existed only there: `scratch/v3_checks/leftovers/`. Test and review leftovers were discarded with the owner's consent. Lost by mistake: two logs of a trial build in `v3-implementation` (`trial_seed7_r2.LCqOMO`, features and dataset, about 10 KB). All its other files had a copy with the same checksum in the primary checkout |
| – | **`v3` is in `data/`** | coordinator, approved by the owner | – | `data/raw/` and `data/processed/` replaced on 2026-12-29 after the merge: 413 files, checksums equal to `scratch/v3/`. The old 413 files are in `scratch/v2.1/`, checksums equal to before the milestone. Without `GFN_DATA_DIR`: 553 uv tests, only the 3 Spark files skipped; 81 Spark tests; validator 32 of 32. Output in `scratch/v3_checks/data_swap/` | Pages about `v2.1` say where their data and code are |

### Questions of workers
| Task | Question | Answer, and where it follows from |
|---|---|---|
| 2 | Three existing tests in `test_session_decay.py` generate sessions with seed 42 for 20–200 made-up users. The brief forbids seed 42. Change them to seed 7? | No, they stay and are allowed. The spec ("Seeds") forbids building the `v3` dataset with seed 42 early; made-up users say nothing about its churn rate. The brief was worded too broadly. Answered by the coordinator |
| 2 | The helper `_make_population` in `tests/test_comparison.py` gives all observation sessions to one user, so nobody is predicted and 17 tests stop with an error (also in `test_retraining.py`). The file belongs to the second task. Change the helper now? | Yes, only the helper, in its own commit, no assertion changed. The spec allows the file in step 3; only the coordinator's division into two tasks put it later. For the scope check of task 2, `tests/test_comparison.py` is therefore an allowed file. Answered by the coordinator |
| 2 | Spark on 50,000 users failed twice on this Mac: 1 GB driver memory is too little, then Spark could not reach itself over the Wi-Fi address. Run it with 4 GB and `SPARK_LOCAL_IP=127.0.0.1`? | Yes. Settings of the machine, not of the features; 4 GB is the value in `docs/full_scale_run.md`. Answered by the coordinator |
| 16 | The task says `--scale full`, which is 200,000 users. Use `--scale small`, 50,000 users? Nothing was built yet | Yes. A mistake of the coordinator in the task; `acceptance.md` says 50,000 users |

**For every Spark run on 50,000 users on this Mac (step 6 and the two populations):**
`PYSPARK_SUBMIT_ARGS="--driver-memory 4g pyspark-shell" SPARK_LOCAL_IP=127.0.0.1`

### Notes on the acceptance tests
- The missed planted bug (5 minutes between starts not checked across a week boundary) is too rare in a small population. Only
  C6 (b) on a build of 50,000 users can show it, so it has to run on the trial build.
- C8 (45–55%) is meant for 50,000 users. A build of 2,000 has about 160 such users and can miss it by chance (56% once).
- C6 (d): a correct generator gives about 1.32–1.37 according to the test author, less than the approximation in `acceptance.md`.
  The threshold of 1.20 stays.

### Kept from the workers
In the primary checkout, not in git: evidence of tasks 1 and 2 in `scratch/v3_checks/`, the trial build (seed 7, read only) in
`scratch/v3_trial_seed7/`, its checksums in `scratch/v3_checks/trial_seed7.sha256`.
**The real build is in `scratch/v3/`** (read only, `checksums.txt` beside it), copied from the worktree `v3-build` and compared.
**Since F4 use `scratch/v3_trial_seed7_r2/` as the trial build** (same raw data, features by the new rule), checksums in
`scratch/v3_checks/trial_seed7_r2.sha256`. C4 fails on the first one by design.

### Commands for steps 6 and 7
From the repository root, with `OMP_NUM_THREADS=1`. BUILD and HOLDOUT/seed_A, seed_B each have `raw/` and `processed/`.
```bash
uv run python -m src.models.comparison train --comparison v3 --data-dir BUILD
# commit docs/model_comparison_v3_frozen.json, then ask the owner for the two seeds
uv run python -m src.models.comparison score --comparison v3 --holdout-dir HOLDOUT --holdout-seeds A B
uv run python -m src.evaluation.comparison_report --comparison v3 --data-dir BUILD --holdout-dir HOLDOUT --holdout-seeds A B
```
The data does not record its generator seed. So the coordinator checks the seed in the log of the generation, not only the
name of the folder. And `src.dataset.validate` must pass on both populations directly before `score` (G16).

### Accepted as it is
- `search_weight` stops if no weight reaches precision 0.75 on val. Very unlikely, and it stops before anything is saved. If it
  happens, the owner decides, because the plan does not say what to do then.

### Noticed, for the write-up
- After the write-up: `v3` generated on another type of processor can differ in the last digit of `decay_floor` (392 of 7,429 values, at
  most 5.6e-17). Whether that changes a session was not examined. The saved `v3` and all results come from the owner's Mac.
- Training on `v3`: the best epoch of the LSTM is the first one in 12 of 20 seeds; the ensemble uses XGBoost alone (weight 1.0) in 10
  of 20 seeds; recall at precision 0.75 on val varies a lot between the seeds (XGBoost 0.186–0.656).
- `tests/test_windows.py:8` still speaks only of sessions "still running" at the cutoff. Wording.
- The validator checks only where the quality columns are null, not their values: it also passes on the trial build with the old
  rule. The values are checked by C4.
- `engagement_decay.py` (a comment) and `data_design.md` ("Noise & Non-Stationarity") say that hot weeks wash out of the
  `vs_baseline` features. The code divides raw values, so they stay in. Older than this milestone, not a change of `v3`.

### Open for the owner
Nothing now. With the PR: the merge, the changes to "Never claim" in `AGENTS.md`, and whether `v3` replaces the data in `data/raw/` and
`data/processed/` (`v2.1` would be kept in another folder).

### Results of the one scoring, 2026-12-29
`models/comparison_v3_results.json`, SHA-256 `545a6a98…`, 10,000 resamples. Recomputed by another model with own code (task 18): equal.

| | Population 7778 | Population 8773 | Result |
|---|---|---|---|
| Predicted users, churn rate | 47,596, 14.82% | 47,607, 15.04% | – |
| **R2** ROC-AUC of XGBoost, mean of 20 seeds | 0.9311 (0.9021–0.9413) | 0.9365 (0.9124–0.9444) | **Missed in both**, band 0.85–0.93 |
| **R3** best model by PR-AUC | LSTM 0.7108 | ensemble 0.7176 | – |
| **R3** recommended by the rule | LSTM | XGBoost | **The populations disagree, none is picked.** On 8773 it is close: the ensemble's advantage over XGBoost ends at 0.0093, the margin is 0.01 |
| **R4** LSTM − XGBoost weekly, PR-AUC | +0.0022 [−0.0089, +0.0135] | +0.0011 [−0.0095, +0.0120] | **Not separated** |
| R5 fewest sessions in weeks 7–8, PR-AUC / ROC-AUC | 0.329 / 0.801 | 0.330 / 0.800 | Every model is far above it |
| R5 ROC-AUC inside about_to_churn | 0.47–0.49 | 0.48–0.51 | No model shows who of them churns |

PR-AUC of all models, 7778 / 8773: logreg 0.691 / 0.702, XGBoost 0.700 / 0.713, XGBoost weekly 0.709 / 0.716, LSTM 0.711 / 0.717,
ensemble 0.705 / 0.718. The coordinator counted the users, the labels, ROC-AUC and PR-AUC again from the raw data and the saved scores: equal.
Hot weeks: 7778 weeks 2 (1.62), 4 (1.62) and 6 (1.58); 8773 weeks 4 (1.50) and 6 (1.77); seed 42 weeks 8 (1.73) and 9 (1.65).

### Test seeds
**8773 and 7778**, written down on 2026-12-29 before any population was generated. Rule, fixed before it was run: the SHA-256 of
`docs/model_comparison_v3_frozen.json` in commit `7579a8f` (`4efa421d72ede6f2…`), read in blocks of 8 hex digits from the left, each
block modulo 9000 plus 1000; the first two different numbers that are not used up. So nobody chose them, and anybody can repeat it.
The populations go to `scratch/v3_holdout/seed_8773` and `seed_7778`. They are scored once, whatever the result.

### Known before scoring
Val ROC-AUC of XGBoost is 0.957 on `v3`, above the band of R2 (0.85–0.93). On `v2.1` it was 0.952 on val, and 0.922 and 0.910 on
populations 1001 and 1002. So R2 can go either way. Written down before the seeds are picked; nothing is changed because of it.

## Findings
| # | Found by | Finding | Severity | Confirmed? | Fixed in |
|---|---|---|---|---|---|
| F1 | Review 1 | `validate.py:162`: the validator accepts two cancels of one user and a downgrade in the first half of the window | blocking | Yes. The trial build has no such case (C7 checks it); the gap is in the validator. Review 2 found the second cancel too (minor) | `9e9a992` |
| F2 | Review 1 | `tests/test_v3_rules.py:231`: an event without a date passes C7 and the validator | important | Yes. The generator never makes one. The test file may only be changed by its author | `9e9a992` (validator), `860507a` (acceptance test) |
| F3 | Review 1 | `generate_payments.py:77`: without any refund, `refund_date` is saved with type null instead of date | blocking | Yes, with a population of one user | `4966a3a` |
| F4 | Reviews 1 and 2 | A session starting exactly at the cutoff cuts a running one to end exactly at the cutoff. That one then counts as ended, so its quality columns depend on the prediction window. The code follows the spec; the spec has the gap | important | Yes. One user of 50,000 in the trial build (U031986). C3 cannot see it, because it changes the tables after generation | Owner agreed on 2026-12-28. `b9137ec`, `ac419a8` (acceptance tests) |
| F5 | Review 1 | `configs/feature_spec.md` describes `vs_baseline`, the slope and `new_game_trial_rate` differently from the code | minor | Text confirmed; older than this change. Changing features is out of scope, so the text has to follow the code | `0e608e2` |
| F6 | Review 1 | `configs/data_design.md:137` calls cancels a strong churn signal, but none is dated before the cutoff | minor | Yes, older than this change | `d70870b` |
| F7 | Review 2 | `src/paths.py:19`: a mistyped `GFN_DATA_DIR` skips all `data` tests with exit 0 | minor | Yes, 56 skipped, exit 0 | `e2e5cb1`, `8fad48c` (acceptance tests) |
| F8 | Review 2 | `DATA_VERSION = "v3"` would label v2.1 results of `comparison.py` and `retraining.py` as v3 | minor | Yes, known before | `a49c9ae` (`comparison.py`). `retraining.py`: `05dc0fa` |
| F9 | Review 2 | The churn band test covers R1b only, R1a has no test | minor | Rejected as a defect: R1a is a result, measured in step 6. The pipeline prints it | – |
| F10 | Review 2 | `AGENTS.md` says 29 checks (now 32) and lists payments without `refund_date` | minor | Yes | with the write-up, step 9 |
| G1 | Reviews 5a and 5b | `comparison.py:439`: populations are not compared with the training build or with each other. Pointed at the build, both are scored, its test users included | blocking | Yes. Needs a wrong path, but then the result is wrong without a warning | `33af59c` |
| G2 | Reviews 5a and 5b | `comparison.py:388`: a frozen file with one seed, another ensemble weight and no checksums is accepted | blocking | Yes. Needs an edited file; git shows that. Missing seeds and checksums can be refused cheaply | `33af59c` |
| G3 | Review 5a | `comparison.py:419`: two scorings at the same time both run; after a failure before the first save the populations are scored again | blocking | Yes. Unlikely with one operator, and the scores are the same each time. Coordinator: minor | `29d58ea` |
| G4 | Reviews 5a and 5b | `comparison.py:446`: if saving the second population fails, the run can neither be finished nor repeated | important | Yes. The disk is 93% full, so this can happen | `29d58ea` |
| G5 | Reviews 5a and 5b | `comparison_report.py:309`: the report accepts raw data that does not belong to the scored users | blocking | Yes. It changes the group analysis and the reference (R5), not R2–R4 | `7ed66f8` |
| G6 | Reviews 5a and 5b | `comparison.py:309`: without `--comparison v3`, v3 data is trained as v2.1, with the v2 waiver as its label | blocking | Yes. Needs `--output-dir` and a forgotten option. The implementer had named it | `33af59c` |
| G7 | Reviews 5a and 5b | `comparison_report.py:468`: for v2.1, `--holdout-seeds 1001` replaces the saved results with those of one population | important | Yes. New with this change | `7ed66f8` |
| G8 | Review 5a | `comparison_report.py:439`: MLflow gets the default number of resamples, not the one used | minor | Yes. No effect with the planned 10,000 | `7ed66f8` |
| G9 | Review 5b | `test_comparison.py:530`: with the check for v3 data removed from `train` and `score`, all 58 tests pass | important | Yes, repeated by the coordinator | `33af59c` |
| G10 | Review 5b | `test_comparison.py:467` cannot fail, `:427` repeats the function it checks | minor | By reading | `7ed66f8` |
| G11 | Review 5b | "Once" holds for each output folder, so v3 can be scored again with `--output-dir` | important | Yes. Accepted as it is: the option exists to repeat a finished run, as for v2.1 | – |
| G12 | Recheck 9a | `comparison.py:225`: the fingerprint depends on the number type. A copy of the build with the counts stored as float is scored as a new population | blocking | Yes, by the script's output. The pipeline never writes such a file. Coordinator: minor, but one line to fix | `0e3ece9` |
| G13 | Rechecks 9a and 9b | `comparison.py:532, 557`: after an interruption while the scores are moved, a second try may use **another** second population, and the first scores are thrown away | blocking | Yes, by the script's output and the code. Caused by the fix of G4. It breaks "scored once" | `0e3ece9` |
| G14 | Recheck 9b | `comparison.py:302`: a run stopped after the last move is complete, but `score` refuses it and `train` trains again | minor | Yes, repeated by the coordinator | `0e3ece9` |
| G15 | Recheck 9b | `comparison.py:464`: `--holdout-seeds 1002 1001` rewrites the saved v2.1 results in another order | minor | Yes, repeated by the coordinator | `0e3ece9` |
| G16 | Rechecks 11a and 11b | `comparison.py:612–618`: the columns of the weekly table are not checked before the populations are written down. With week 1 missing in the second population, the first is scored, the second fails, and the repaired file is refused as other data. The run cannot be finished | important | Yes, by the script's output and the code. No wrong result, it stops with an error. `src.dataset.validate` finds the missing week (4 of 32 checks fail; tried by the coordinator). It does not find week numbers stored as float, but that case can be repaired | Accepted by the owner on 2026-12-28, with the validator directly before `score` |

## Freeze
- Commit: `7579a8f`; model checksums: in `docs/model_comparison_v3_frozen.json`, and all 82 files in `scratch/v3_checks/models_v3.sha256`
- Test seeds, after the freeze: 8773 and 7778, on 2026-12-29. The owner left the choice to the coordinator, who used a rule ("Test seeds")

## Was it worth it?
- **Fix rounds:** 2 for the data part, 2 for the comparison code (the limit in both), 1 for the write-up.
- **Findings confirmed / rejected:** 25 / 1 (F9). Of the confirmed ones, two were accepted as they are (G11, G16). The review of the
  write-up had 11 more points, all confirmed.
- **Found only by one reviewer:** 16 of 26. So the second reviewer was worth it.
- **Three findings of the second round (G13–G15) and G16 were caused by fixes.** The recheck found them.
- **Errors of the coordinator:** `--scale full` instead of `small` in the task of the build, found by the worker before anything was built.
- **Found only by GitHub:** one test that depended on the rounding of the processor. No check on the Mac could see it.
- **Errors found after the merge:** open.
