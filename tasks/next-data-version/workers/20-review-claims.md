Try to refute the write-up of data version `v3`. Target: `git diff f82d2f3...876e1bc`, seven Markdown files. The new one is `docs/model_comparison_v3.md`.

**Read:** the diff; `tasks/next-data-version/spec.md` and `acceptance.md`; `docs/model_comparison_plan.md`; "Never claim" in `AGENTS.md`. Do not read `log.md` or `workers/`.

**Sources of the numbers,** read only, in `/Users/willkczy/Projects/gfn-churn-prediction`:
| What | Where |
|---|---|
| Results of the comparison | `models/comparison_v3_results.json`, saved scores `models/comparison_v3_predictions_{7778,8773,val}.parquet` |
| Frozen choices, val scores | `docs/model_comparison_v3_frozen.json` |
| Recomputation | `scratch/v3_checks/task18/recompute.md` |
| Checks of the real build, R1 | `scratch/v3_checks/task16/` |
| Real build, test populations | `scratch/v3/`, `scratch/v3_holdout/seed_7778`, `seed_8773` |
| `v2.1` | `data/raw/`, `data/processed/`, `models/comparison_v2_1_results.json`, `docs/model_comparison_frozen.json` |

The author compared 86 numbers by script (`scratch/v3_checks/task19/`). Do not trust that: take the numbers from the text yourself.

**Check:**
1. **Numbers.** Every number in the changed lines against its source, rounding included. Name the ones that no file supports. Look at those the author calculated and that are in no results file, for example the feature averages in hot weeks, 13,639 sessions, 99 user-weeks, 13,913 AFK sessions, and churn by persona.
2. **Statements.** For every sentence that claims something: which number supports it, and does that number carry it? Look for causes that were not examined, "equal" where only "not separated" was shown, a range read as proof, and a secondary measure used for a recommendation.
3. **The miss.** The owner uses `v3` with the missed AUC band recorded; a waiver is not a pass. Does every document that names `v3` as the current version say so in the same place? Does any wording make the miss smaller than it is?
4. **"Never claim".** No row may be weaker than before. Does any changed text break a row, an old one included? The limited row about future information: is it right for `v3`, or does it now suggest that `v3` surely uses none?
5. **Contradictions** between the seven files, with the code at `876e1bc`, or with the approved spec and criteria. Statements about `v2.1` that were true and are now wrong or gone.
6. **Commands** in the text: do the modules, options and paths exist? `--help` and dry checks only.
7. **Missing.** What would a reader have to know to not be misled, and does not find?

**Rules:** read only; scripts and output in `scratch/` of your worktree; no training, no scoring, no report run into `models/`, no new population. Keep each script to about a minute. Report only what you can show. Style and taste are not findings.

**Report,** at most 500 words, in `scratch/review_claims.md`: each finding with file and line, the words, the source and its value, what is wrong, and blocking / important / minor. Then what you checked without a finding, and what you did not check.
