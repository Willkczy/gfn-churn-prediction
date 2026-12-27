# Full-Scale Run: 200K Users (M9)

## Does more data help?

Rules, written and committed before the 200K-user data existed and before any model was trained on it.

**Question:** does XGBoost get better with four times the users? Settings are the unchanged `XGB_PARAMS`; there is
no hyperparameter search. This does not re-test Phase 4, whose criterion stays **not met**.

**Data:** 200,000 users, generator seed 42, split 70/15/15 as always: about 140,000 train, 30,000 val, 30,000 test.
Seed 42 also gives the same hot event weeks (8 and 9) as the 50K data.

| Group | Trained on | Early stopping on | Models |
|---|---|---|---|
| `full` | all train users | all val users | 5 seeds |
| `quarter` | one of four separate quarters of train, about 35,000 users | the matching quarter of val, about 7,500 | 4 quarters × 5 seeds |
| `quarter_full_val` | the same quarters of train | all val users | 4 quarters × 5 seeds |

- A `quarter` is what a 50K-user project has. Four of them show how much the result depends on which users are
  drawn, which the earlier comparisons could not show.
- `quarter_full_val` is only there to explain a difference: the larger val set also makes early stopping steadier.
- Seeds are 42, 0, 1, 2, 3, as before. Every seed and every quarter counts.
- All models are scored once, on the same 30,000 test users.

**Primary measure:** mean PR-AUC of `full` minus mean PR-AUC of `quarter`, with a 95% range from 2,000 resamples
of the test users (the same for both groups), the seeds and the quarters.

| 95% range | Verdict |
|---|---|
| entirely above 0 | more data helps |
| entirely below 0 | more data hurts |
| includes 0 | no difference shown |

The size is read against 0.01, the margin of `docs/model_comparison_plan.md`: a gain below that would not have
changed the model choice there.

**Also reported, without effect on the verdict:** ROC-AUC; recall when flagging as many users as the train churn
rate; the number of trees; recall and precision at the val threshold for precision ≥ 0.75. That last pair is
unstable (see "Independent check" in `docs/phase4_results.md`).

**Known limits:** four quarters give only a rough picture of the draw of train users. Everybody comes from one
generator run and one period, so a new period, which hurt XGBoost most in `docs/model_comparison.md`, is not
tested. v2 missed its AUC band (test 0.9400, band 0.85–0.93); the owner waived that, it did not pass, and the
200K data uses the same generator.
