A reviewer compared your write-up (`876e1bc`) with the sources. No result number is wrong, and the miss of R2 is stated everywhere. These points need a correction. The coordinator confirmed the countable ones. Continue on your branch, on top of `876e1bc`. The full report: `/Users/willkczy/orca/workspaces/gfn-churn-prediction/v3-review-claims/scratch/review_claims.md`.

For each point: correct it, or say with evidence why it is right as it is.

**Important**
1. `AGENTS.md:47`, "Never claim": you limited "The features use no future information" to `v2` and `v2.1`. That weakens the owner's rule: it now suggests that the claim is allowed for `v3`. **Put the general row back as it was.** Its reason may say: in `v2`/`v2.1`, 19,267 sessions still running at the cutoff leak a little; `v3` fixes this known leak, and its tests cover the changes named in C3 and C4, not every possible way.
2. `docs/model_comparison_v3.md:97, 108`: "None can tell who in it leaves" and "a weak signal exists that no model uses" say more than the numbers do. Shown is: no range lies wholly above 0.5, and the LSTM on 7778 lies wholly below it (0.473, 0.457–0.489). The early sessions have no range, and they enter the models through the baseline ratios. Say what was measured.
3. `docs/model_comparison_v3.md:96`: "78% of all churners" is right only among the **predicted** churners (77.91% and 78.37%). Among all churners it is 74.54% (5,908 of 7,926) and 75.15% (6,007 of 7,993).
4. `AGENTS.md:79–85`: the command for the Spark tests lacks `GFN_DATA_DIR=<build>`. Without it, they use a sample of the old data in `data/`.
5. `AGENTS.md:53–55`: add that generator seed 7 was used for the trial builds and must not be used to test models later (spec, "Seeds"). It was not scored, so keep it apart from the used-up list.

**Minor**
6. `docs/model_comparison_v3.md:24`, `AGENTS.md:51`: "its users differ", "other users". The 50,000 users of seed 42 are the same as in `v2`; the **predicted** users (48,586) and the sessions differ. The ban on comparing stays.
7. `configs/data_design.md:164`: hot weeks do not "affect all users equally". The factor is the same, but counts are rounded and zero stays zero.
8. "Not their values" (`AGENTS.md:103`, `data_design.md:356`, `feature_spec.md:49`, `temporal_conventions.md:95`): the validator does check their range (`validate.py:334–365`: ratios within 0–1, others not negative). It does not calculate the values again.
9. `AGENTS.md:147–148`: 13,913 are the free-tier timeouts **longer than 60 minutes**, not "1–12 hours". AFK sessions in the free tier are 14,992, from 5 minutes on.
10. `docs/model_comparison_v3.md:133`: "Build commands: `AGENTS.md`" does not lead to the generation and the dataset step. Name all steps with `--scale small` and the seeds.
11. `configs/feature_spec.md:121`: "the same in each split" contradicts 13.12% and 13.14% right after it. `PROJECT_PLAN.md:21`: "0.25 less per week" leaves out the floor for partial churners (`generate_session_logs.py:252–256`).

Look for the same mistakes elsewhere in your text, above all points 2, 3 and 6.

**You may edit** the seven files of your first task, nothing else.
**Done when** your number check passes with the new numbers added, ruff passes, only Markdown changed, and everything is committed.
**Report,** at most 250 words: for each point, corrected (new words) or why not; the final list of changes to "Never claim" word for word; other places you corrected.
