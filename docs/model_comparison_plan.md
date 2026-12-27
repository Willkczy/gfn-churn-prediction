# Model Comparison Plan

Written 2026-12-26 and committed before any model was trained and before the new test data was
generated. **Not changed after that.** Settings: `src/models/comparison_config.py`. Results:
`docs/model_comparison.md`.

## Purpose

Decide which model to deploy later. This does not re-test Phase 4: the M7 criterion stays **not met**.

## Data

**Training and choices:** train (34,999 users) and val (7,499) of `v2.1-feature-fix`. The old test split
has been looked at many times and is not used at all; no code of this comparison opens it.

**Final scores:** two new populations of 50,000 users each, with the v2 generator unchanged.

```bash
python -m src.data_generation.run_all --scale small --seed 1001 --output-dir scratch/holdout/seed_1001/raw
spark-features scratch/holdout/seed_1001/raw scratch/holdout/seed_1001/processed/weekly_features.parquet
python -m src.dataset.pipeline --raw-dir scratch/holdout/seed_1001/raw --processed-dir scratch/holdout/seed_1001/processed
python -m src.dataset.validate --raw-dir scratch/holdout/seed_1001/raw --processed-dir scratch/holdout/seed_1001/processed
```

The same for seed 1002. `src.dataset.pipeline` splits each batch into three files; they are put back
together and all 50,000 users are scored.

- The batches are scored **separately**. Both use the user_ids U000001–U050000 for different people, so
  they are never joined or pooled.
- Failed `validate` checks are reported. A batch is replaced or repaired only if its files are broken
  (missing users, mismatched labels), never because of its scores.
- **v2 missed its AUC band** (test 0.9400, band 0.85–0.93). The owner waived that; it did not pass. The
  waiver covers v2.1 and everything here.

**Known in advance: the new batches are another period, not only other users.** The generator draws the
"hot event" weeks from the seed. In such a week everybody plays 1.3–1.8 times as much.

| Seed | Hot weeks (multiplier) |
|---|---|
| 42 (train, val) | 8 (1.73), 9 (1.65) |
| 1001 | 1 (1.73), 7 (1.34), 10 (1.40) |
| 1002 | 4 (1.49), 5 (1.58), 9 (1.47) |

Week 8 is the last week the models see, and it is hot only in train and val. Scores may therefore drop for
every model, and by different amounts. A deployed model would face the same change, so nothing is
corrected for it. The churn rate can differ too, and PR-AUC depends on it: compare models within a batch,
not batches with each other or with Phase 4.

## Models

From simple to complex. Existing settings from `src/models/config.py`, no search.

| | Name | Input | Model |
|---|---|---|---|
| – | `logreg` | the 42 features of A | logistic regression, the minimum standard |
| A | `xgb` | 42 features per user: averages over weeks 5–8, week 8 values, slope, static values | XGBoost, `XGB_PARAMS` |
| B | `xgb_weekly` | 122 features per user: 28 weekly features × 4 weeks + 10 static values | XGBoost, same settings as A |
| C | `lstm` | 38 features × 4 weeks, filled and scaled as in Phase 4 | `LSTM_PARAMS`, `LSTM_TRAIN_PARAMS` |
| D | `ensemble` | scores of A and C | M7 method: `w * A + (1 - w) * C` |

- **Five seeds each: 42, 0, 1, 2, 3.** Every seed counts, including one that stops training early.
- A and B leave missing values empty, which XGBoost handles itself. A static value is the same in all four
  weeks, so B gets it once.
- **D:** seed `s` combines A and C of seed `s`. Its `w` comes from 0.0, 0.1, …, 1.0 and has the highest val
  recall at precision ≥ 0.75; ties go to the higher val PR-AUC. So there are five weights.
- **Logistic regression:** missing values become the train median plus a yes/no column "was missing"; then
  scaling fitted on train. Its solver has no randomness, so the five seeds must give the same model. This
  is checked.
- Val is used for early stopping, the weights of D and the calibration below. Nothing else is chosen.

**Order of work.** Train everything, then save all models, weights and calibrations together with their
file hashes and commit the hashes. Only then score the new batches, once. If a bug turns up after scoring,
it is fixed, and both sets of numbers are reported.

## Measures

Per batch, each the mean over the five seeds.

| | Measure | Definition |
|---|---|---|
| **Primary** | PR-AUC | `average_precision_score` |
| Secondary | ROC-AUC | |
| Secondary | Recall when flagging a fixed share | flag the users with the highest scores, as many as the train churn rate × 50,000. Users tied at the cut count proportionally |
| Secondary | Brier score, lower is better | mean squared difference between score and outcome |

All models weight churners about 6 times, so their raw scores are too high as probabilities and the raw
Brier score mostly shows that. It is therefore reported twice: raw, and after calibration (a one-variable
logistic regression on the log-odds of the score, fitted on val for each model and seed). Calibration does
not change the ranking, so no other measure moves. Reference: giving everybody the train churn rate.

**Secondary measures do not change the recommendation.**

## Range of a difference

10,000 resamples per batch. Each one

1. draws 50,000 users with replacement from the batch, the same users for both models;
2. draws 5 of the 5 seeds with replacement for each model;
3. takes the difference of the two mean scores.

The 95% range runs from the 2.5th to the 97.5th percentile. Seeds are drawn separately for the two models,
because seed 0 of XGBoost has nothing to do with seed 0 of the LSTM. The exception is D against A or C: D is
built from them, so both sides get the same seeds.

Also reported, without effect on the decision: the range with users only, and the range when all models get
the same seeds.

## Recommendation rule

For each batch:

1. **Best model** = highest mean PR-AUC among A, B, C, D. It stays fixed during resampling.
2. Go through A, B, C, D in this order. Recommend the first one for which the **upper end of the 95% range of
   (best − this model) in PR-AUC is below 0.01**. The best model itself always qualifies.

If the batches disagree, both recommendations are reported and none is picked. Logistic regression cannot
be recommended. If it meets the same condition or beats a candidate, the results say so.

## Inside `about_to_churn`

Phase 4 found that the models recognize the `about_to_churn` group but not who in it really churns. For each
model and batch:

- **ROC-AUC inside the group**, churners against the rest, mean of five seeds with its 95% range. 0.5 is a coin
  flip. A model "can tell them apart" only if the whole range is above 0.5; how far above says how useful it is.
- ROC-AUC for recognizing the group among all users.
- Two references: the PR-AUC of scoring each user with the train churn rate of their persona (group known
  perfectly, nothing else), and the ROC-AUC inside the group of "fewer sessions in weeks 1–4".

`persona` is used only for this analysis, never as a feature.

## Limits known in advance

- **When the range is wide, the rule leans towards the best model**, even if that is a complex one. It asks for
  evidence that the simpler one is good enough.
- With only five seeds, resampling makes the seed part of the range about 10% too narrow.
- The range covers seeds and test users. It does not cover another draw of the training users.
- C still gets the fill values listed as misleading in the v2.1 work, such as −1 for "days since last
  payment" when there was none. The owner has not decided on them, so they stay. C and D may lose a little.
- The data is synthetic. The result is about this generator, not about real players.
