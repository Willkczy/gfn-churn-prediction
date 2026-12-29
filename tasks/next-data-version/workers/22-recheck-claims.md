Please recheck **your own findings** on the write-up of `v3`, and only those. First run `git switch --detach c3f842f` in your worktree (your files in `scratch/` stay). The corrections are `git diff 876e1bc c3f842f`.

The author accepted all of your points and corrected them:
- "Never claim": the general row about future information is back, with a longer reason
- inside `about_to_churn`: only what was measured; how the models use the session counts "was not examined"
- 77.9% and 78.4% of the **predicted** users who churn
- `GFN_DATA_DIR=<build>` in the command for the Spark tests; seed 7 in its own paragraph
- users, hot weeks, what the validator checks, AFK sessions, build steps, split rates, decay floor

**For each finding:** corrected, not corrected, or the correction is wrong itself. Check new numbers and the new commands (`--help` and dry checks only). New findings only if a correction caused them.

The rules of your first task still hold: read only, scripts in `scratch/`, no training, scoring, report or new population, do not read `log.md` or `workers/`.

**Report,** at most 200 words, in `scratch/recheck_claims.md`: one line for each finding, details only for what is still open, with blocking / important / minor.
