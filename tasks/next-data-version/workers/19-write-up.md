Write up data version `v3` and its model comparison, so that a reader who was not there understands what changed, what was measured and what it does not show.

**The owner's decision of 2026-12-29:** `v3` is used as the project's data version although it missed its AUC band (R2). The miss is recorded and waived. **A waiver is not a pass.** Every document that names `v3` as the current version says so in the same place.

**Read first:** `AGENTS.md` ("Never claim", "Conventions"); `tasks/next-data-version/spec.md` and `acceptance.md`; `docs/model_comparison_plan.md`. As a model for form and length: `docs/model_comparison.md`. Do not read `workers/`. From `tasks/next-data-version/log.md` you may read "Owner's decisions", "Noticed, for the write-up", "Accepted as it is", "Test seeds" and "Known before scoring".

**Every number comes from a file, not from this text or the log.** In `/Users/willkczy/Projects/gfn-churn-prediction`, read only:
| What | Where |
|---|---|
| Results of the comparison | `models/comparison_v3_results.json` |
| Frozen choices, val scores | `docs/model_comparison_v3_frozen.json` (commit `7579a8f`) |
| Report with tables | `scratch/v3_checks/step7/report.log` |
| Recomputation by another model | `scratch/v3_checks/task18/recompute.md` |
| Checks of the real build, R1 | `scratch/v3_checks/task16/` (`report.md`, `R1_churn.log`) |
| Real build, test populations | `scratch/v3/`, `scratch/v3_holdout/seed_8773`, `seed_7778` (`logs/` has users, rows and hot weeks) |
| `v2.1` for comparison of the raw data | `data/raw/`, `data/processed/` |

**Write:**
1. **`docs/model_comparison_v3.md`** (new, at most 1,300 words): outcome first (R1 met, R2 missed and waived, R3 the populations disagree and none is picked, R4 not separated); data, users and seeds, and how the two test seeds were fixed; the measures with ranges in tables; R5 (secondary measures, inside `about_to_churn`, the score without a model); what was known before scoring (val ROC-AUC); the recomputation and what it did not check; limits; commands to reproduce.
2. **`configs/data_design.md`, `feature_spec.md`, `temporal_conventions.md`:** most of it was written with the code. Add what is now known: results of the build (churn rates, rows), R2 with the waiver, the limits listed in the spec under "Known and left as they are", the accepted gap of the scoring code (after the first prediction a damaged population file cannot be repaired; so `src.dataset.validate` runs directly before `score`), and that the validator checks where the quality columns are null, not their values. Correct "Noise & Non-Stationarity": hot weeks do **not** wash out of the `vs_baseline` features.
3. **`AGENTS.md`,** only what is now wrong or missing: 29 → 32 checks; `refund_date` in the schema and the row counts of `v3`; `GFN_DATA_DIR`; the Spark settings for 50,000 users on this Mac (`JAVA_HOME`, `PYSPARK_SUBMIT_ARGS="--driver-memory 4g pyspark-shell"`, `SPARK_LOCAL_IP=127.0.0.1`); the "known violation" of the cutoff rule and the leak row belong to `v2`/`v2.1`; used-up test users (add 8773 and 7778; the test split of `v3` was never scored); where `v3` is. "Never claim" holds the owner's rulings: you may add rows for `v3` and limit the leak row to `v2.1`, but remove none. List every change to that table in your report, because the owner has to approve it.
4. **`PROJECT_PLAN.md`:** the progress checklist and dated entries in the decision log: `v3`, the two decisions on the cutoff rule and the scoring gap, R2 missed and waived. **`README.md`:** only numbers that are now wrong.

**Say plainly:**
- `v3` lives in `scratch/v3/` on the owner's Mac and is not in git. `data/raw/` and `data/processed/` still hold `v2`/`v2.1` there until the owner replaces them, so the `data` tests need `GFN_DATA_DIR`.
- Phase 4, the drift report, the retraining simulation and the 200K run belong to `v2`/`v2.1` and are not repeated. The M7 criterion stays **not met**.

**Do not claim:** that `v3` or its models are better or worse than `v2.1` (other users, other sessions); that one of the models is the best on `v3`; that the LSTM and XGBoost on weekly values are equally good (not separated is not equal); what each single fix changed; why R2 was missed, unless a file shows it. No "nearly passed".

**You may edit:** the files named above. No code, no results files, no `tasks/`, no `STATUS.md`. If code and docs disagree, report it.

**Done when:**
- each number in your text was compared with its file by a script in `scratch/`; keep its output
- `git grep` finds no statement in the edited files that is wrong for `v3` (list what you searched for)
- `uv run ruff check src/ tests/` passes and nothing but Markdown changed
- everything is committed, one commit per document group

**Report,** at most 350 words: the commits; the changes to "Never claim" word for word; contradictions you found and what you did; what you left out; what you did not verify.
