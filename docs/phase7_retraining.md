# Retraining Simulation (M11, step 3)

## Outcome

- **The rule says: replace the old model.** The new one has the higher PR-AUC for all users (0.856 against 0.615) and for
  the users still playing (0.206 against 0.128).
- **It should not be used all the same.** At its own threshold it flags people who have already left. Of the 331
  churners who were still playing, all five new models find **none**. The old models find 66–69.
  *(Independent check, below: this comes from the threshold, which was chosen on all users. With the same number of
  flags the new model finds more of them than the old one.)*
- **The comparison is mostly about this data, not about retraining.** In the new window 72% of the churners had
  already stopped two weeks before the prediction. In the old window it was 7% (val users).
- **A rule without a model beats the old model** in both groups, and the new model is not shown to be better than that
  rule for the users still playing.

What did work is the procedure: windows as parameters, both models on the same unseen users at the same time, and the
rules fixed first. The rule lacked a check of who gets flagged. It was not changed after the result.

v2 missed its AUC band (test 0.9400, band 0.85–0.93). The owner waived that; it did not pass. The Phase 4 criterion
stays **not met**; nothing here tests it.

## Rules, fixed before any result

Written on 2026-12-27, before the labels of weeks 11–12 were computed and before any model was trained or
scored on the new window.

**Question:** two weeks have passed. Is XGBoost trained on the newer window better than the one we have?

| | Baseline | Observation | Prediction (label) |
|---|---|---|---|
| Old window, the standard dataset | weeks 1–4 | weeks 5–8 | weeks 9–10 |
| New window | weeks 3–6 | weeks 7–10 | weeks 11–12 |

**Why these lengths.** The plan (IMPLEMENTATION_PLAN.md, M11) asks for observation 7–10 and prediction 11–12. That
is 4 and 2 weeks, the same as the standard windows, so there is no conflict in length. The plan does not mention the
baseline. It moves along (weeks 3–6 instead of staying at 1–4), so that every feature means the same in both windows
and the old model can score the new one. There is one conflict with `temporal_conventions.md` §2: weeks 11–12 were
"not used in labeling". They are now, for this simulation only.

**Models**, five seeds each (42, 0, 1, 2, 3), unchanged `XGB_PARAMS`, no search:

- **Old:** the existing files `models/comparison_v2_1_xgb_seed*.json`. Not retrained.
- **New:** trained on the new window with the same train users, early stopping on the same val users.

XGBoost because the plan says so. `docs/model_comparison.md` recommends the LSTM for deployment.

**Same users, same time.** Every user stays in the split they have in the standard dataset (`--split-from`). Both models
score the same 7,502 test users, with features from weeks 7–10 and labels from weeks 11–12. Neither model has seen
these users or these labels. They are scored once. The test labels of the old window (weeks 9–10) are not used.

**Two groups of test users**, each with its own verdict:

1. **All users.** The project's definition of the task.
2. **Still playing:** at least one session in weeks 9–10, the last two weeks before the prediction. Somebody who has been gone for two weeks
   cannot be warned about any more; this is the group where a prediction is useful.

**Measure:** mean PR-AUC of the five new models minus mean PR-AUC of the five old ones, with a 95% range from 2,000
resamples of the test users (the same for both) and of the seeds.

| 95% range | Verdict |
|---|---|
| entirely above 0 | new model better |
| entirely below 0 | new model worse |
| includes 0 | no difference shown |

**Replace the old model** if the new one is better for the users still playing and not worse for all users. Otherwise
keep the old one.

**Also reported, without effect on the decision:** ROC-AUC; recall when flagging as many users as the churn rate of
that group in the new train split; and the score of a rule without a model, "fewest sessions in the last two
weeks".

### What is already known to be wrong with this test

- **For all users the new window is much easier, by construction.** The generator lets full churners (about 10% of
  all users) stop for good in week 9. In the new window they have two empty weeks in their features and are certain
  to have two more in the label. High scores for all users say nothing about finding churners in time.
- **Nobody starts to leave after week 8.** The generator has one wave of leavers. Churners who still played in
  weeks 9–10 are mostly casual users in a quiet fortnight and partial churners.
- **The new model has the easier job.** It is tested in the period it was trained on, the old one two weeks after
  its period. The fair question, which model is better in weeks 13–14, cannot be answered: the data ends at week 12.
- One population, one split, five seeds. The ranges do not cover another draw of training users.
- v2 missed its AUC band (test 0.9400, band 0.85–0.93). The owner waived that; it did not pass. It applies here too.

## Result

Scored once on 2026-12-27, after the rules (`15760c7`) and the code (`570a4a4`) were committed.

| PR-AUC, mean of five seeds (lowest–highest) | All users | Still playing |
|---|---|---|
| Test users | 7,502 | 6,480 |
| Churners | 1,166 (15.5%) | 331 (5.1%) |
| Old model | 0.615 (0.570–0.688) | 0.128 (0.109–0.163) |
| **New model** | **0.856** (0.854–0.858) | **0.206** (0.202–0.214) |
| No model: fewest sessions in the last two weeks | 0.732 | 0.189 |
| **New − old** | **+0.241** | **+0.078** |
| 95% range | +0.193 to +0.282 | +0.051 to +0.106 |
| Verdict | better | better |

A random order would score 0.155 and 0.051. Compare columns only within this table: the churn rates differ.

| | All: old | All: new | Still playing: old | Still playing: new |
|---|---|---|---|---|
| ROC-AUC | 0.905 | 0.960 | 0.769 | 0.891 |
| Recall when flagging 15.9% / 5.1% of the users | 0.699 | 0.750 | 0.178 | 0.215 |

For the still-playing group the difference in that recall has a range of −0.008 to +0.085, so it is not shown.

### What the models flag

At the threshold each model would be used with (best F1 on its own val users):

| Still playing, 331 churners | Users flagged | Churners among them |
|---|---|---|
| Old models | 369–536 | 66–69 (14% of those flagged) |
| New models | **2–5** | **0** |

The new model learned the easy pattern: two empty weeks, so gone. Those users get such high scores that the
threshold ends up above everybody else. A score like PR-AUC looks at the order only and does not show this.

## Why

Looked at after the scores were known. These are explanations, not tested claims.

- **The new window asks an easier question.** Full churners stop for good in week 9. In the new window that is in
  the features, so 835 of 1,166 test churners had no session in weeks 9–10.
- **The old model hardly knows such users.** In its own window only 73 of 1,021 val churners had stopped two weeks before.
  It scores people
  who are gone (0.61 on average, seed 42) about the same as `about_to_churn` users who still play (0.64).
- **Who still churns while playing:** 259 of the 331 are casual users in a quiet fortnight, 61 `about_to_churn`, 11
  regular. For the casual ones, playing little is nearly all there is to know, and the rule without a model uses just that.
- **New model against that rule** (added afterwards, not part of the decision): +0.123 for all users, range
  +0.107 to +0.139; for the users still playing +0.017, range −0.001 to +0.038.
- Early stopping was steadier this time: the new models have 24–54 trees, the old ones 9–73.

## What this does not say

- Not that a model should be retrained every two weeks. The new model had the easier job (see the rules), and which one is better in
  weeks 13–14 is unknown.
- Not how fast a model ages. Time, the event weeks and the wave of leavers all changed at once.
- Not anything about the LSTM.

## Before this can be a real retraining process

1. **Define who is predicted.** Train and test only on users who still played recently. That is a change of the task, and
   the owner's decision.
2. **Check what gets flagged,** not only a ranking score: for example, a minimum recall among users still playing.
3. **Compare with a rule without a model** every time.
4. **More weeks of data,** with users who start to leave at different times, so that a model can be tested in the
   period after its training.

## Checks

- Labels, the still-playing group and the rule were recomputed from the raw sessions: equal for all 7,502 users. No test user
  is in the train split.
- PR-AUC and the ranges were recomputed with scikit-learn and separate resampling: same means, ranges within 0.003.
- 26 of 27 validation checks pass on the new window. `labels_stratified` fails (15.9%, 15.1%, 15.5%), as expected: users keep
  their old split, so the new labels are not spread evenly on purpose.

## Independent check (2026-12-27)

A second session tried to refute this page. Nothing was retrained. The rules, the result and the verdict of the rule
are unchanged.

**Reproduced.** Scoring the ten saved models again gives the saved scores exactly. PR-AUC, the ranges, the flag
counts, the 72% and the 7%, and the personas of the 331 all come out as above (ranges within 0.004). The three splits
hold the same users in the same order as the standard dataset, and labels and the still-playing group equal a
recount from the raw sessions.

**No look into the future.** A copy of the raw data with everything from week 11 on removed (497,130 sessions, the
payments and the subscription events; 10,573 sessions cut off at the boundary) gives the same weekly features for
weeks 7–10 in all 200,000 rows and 40 columns, bit for bit.

*Correction (second review, 2026-12-27):* this holds for sessions that start after the cutoff, not for the 10,573 that run
across it. The copy kept their exit type, disconnects, frame drops and average quality, which are values for the whole
session. So the features do contain some information from after the cutoff, in both windows. What that changed in the scores
here was not measured; for the standard window see "Second review" in `docs/model_comparison.md`.

**"Finds none" is a statement about the threshold, not about the model.** The threshold was chosen for the best F1
among *all* val users, where 72% of the churners are already gone, so it sits above every user who still plays.
Flagging the same number of still-playing test users with each model, highest scores first:

| Users flagged among the 6,480 still playing | Old models find | New models find | Rule without a model |
|---|---|---|---|
| 331 | 55–63 | 64–78 | 68 |
| 369 | 58–66 | 70–86 | 77 |
| 536 | 67–89 | 113–127 | 114 |
| 1,000 | 98–163 | 196–214 | 192 |

(Of 331 churners; lowest–highest of five seeds; ties in the rule broken at random and averaged.) With a threshold
chosen on the val users still playing instead (0.45–0.49), the new models flag 1,076–1,273 of the 6,480 and find
226–252 of the 331.

So, for the users still playing:

- **Holds:** the new model must not be used with the threshold chosen on all users. And it is hardly better than the
  rule without a model (PR-AUC +0.017, range −0.001 to +0.039).
- **Does not hold:** that the new model is worse than the old one at finding them. With the same number of flags it
  finds more in every row above, which is what its higher PR-AUC already said.

All of this was looked at after the scores were known, on test users that had been scored. Nothing was chosen with
them. Whether to replace the old model stays the owner's decision; "it finds none" is not by itself a reason.

**The rule without a model against the old model:** +0.117 for all users (range +0.070 to +0.159) and +0.062 for the
users still playing (+0.034 to +0.088), so "beats the old model" holds in both groups.

## Reproduce

Since 2026-12-29 `data/` holds `v3`, and the feature and dataset code follows the rules of `v3`. For the numbers on this page, use a
separate clone at commit `0f72681` and copy `scratch/v2.1/raw/` and `scratch/v2.1/processed/` into its `data/`. This was not tried.

```bash
# In the Spark environment
python -m src.feature_engineering.pipeline --input-dir data/raw --output-path DIR/weekly_features.parquet --obs-start-week 7

uv run python -m src.dataset.pipeline --processed-dir DIR --obs-start-week 7 --split-from data/processed
uv run python -m src.dataset.validate --processed-dir DIR --obs-start-week 7    # labels_stratified fails, see "Checks"
uv run python -m src.models.retraining --processed-dir DIR    # refuses to score twice
uv run python -m src.models.retraining --log                  # MLflow
```

Files: `models/retraining_v2_1_*`. MLflow: 10 runs, old and new models, with the tag `role=retraining-simulation`.
To compare them, filter by `tags.role = "retraining-simulation"` and group by the tag `age`.
