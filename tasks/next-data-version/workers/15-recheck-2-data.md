Please recheck two points of the data part, and only those. This was the last fix round: a confirmed finding that is still open goes to the owner. So be exact about what is really open and how it can happen.

First run `git switch --detach a1f2a9e` in your worktree (your files in `scratch/` stay). The changes are `git diff 8fad48c a1f2a9e`.

**1. A session that ends exactly at the cutoff.** You both reported that a session starting at 2024-02-26 00:00 could cut a running one, which then counted as ended. The owner decided on 2026-12-28 and changed the spec and C4:

> The eight quality columns use only sessions with `end_time` < cutoff. A session that ends exactly at the cutoff does not count, because a session that starts at the cutoff may have ended it. All other features keep using the running sessions with their minutes before the cutoff.

> C4: Compute the eight columns again from `<build>/raw` without the project's feature code. Equal for all users and weeks (tolerance 1e-9); null exactly where no session of that week ended before the cutoff.

The author's answer: `b9137ec`; the acceptance tests were adapted by their own author in `ac419a8`. The new trial build is `/Users/willkczy/Projects/gfn-churn-prediction/scratch/v3_trial_seed7_r2` (read-only). It should differ from the old one, `…/scratch/v3_trial_seed7`, only in 19 user-weeks and only in the quality columns.

**2. The version label.** `src/models/retraining.py` took `DATA_VERSION` from `config.py`, which is `v3` now. The owner allowed one change there: its own label `v2.1-feature-fix`. The author's answer: `05dc0fa`.

**Please check:**
- the rule in the code, the validator, the three documents in `configs/` and the tests: does any place still say or do "≤", or contradict another?
- your own recalculation of the eight columns from the raw data against the new build
- can anything that starts at or after the cutoff still change a feature, by any way through the generator or the features? Think of the generator too: a later session that cuts, moves or renumbers an earlier one
- other window starts (`--obs-start-week 7`, cutoff 2024-03-11)
- is the label right everywhere the file uses it, and did nothing else change there?

New findings only if these changes caused them, or if they answer the third question.
Known, not to be reported again: the validator checks only where the quality columns are null, not their values (C4 does that); C3 as approved covers only sessions that run across the cutoff.

The rules of your first task still hold: read only, scripts and output in `scratch/`, no sessions with seed 42 for the real users table, nothing written to the trial builds, `data/`, `models/` or `docs/`, do not read `log.md` or `workers/`. Reviewer 1 (Codex) may run the small Spark tests, reviewer 2 (Claude) please not, so that only one of you uses Spark. Keep each script to about a minute.

**Report,** at most 200 words, plus reproductions for anything open: for each of the two points, fixed or not fixed, with the command that shows it, and your answer to the third question. Write it to `scratch/recheck_2.md` and give the absolute path.
