# Retraining Simulation (M11, step 3)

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
