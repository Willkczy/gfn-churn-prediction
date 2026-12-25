# Phase 4 Results

XGBoost v2, an LSTM, and their weighted average, on the hardened synthetic data (v2).
Written 2026-12-25. **CHECKPOINT 4 is open:** the owner has not yet decided whether Phase 4 closes.

## Outcome

**The pre-registered success criterion is NOT met.**

> At precision ≥ 0.75 on the test set (threshold chosen on val), the ensemble's recall must exceed
> XGBoost v2's recall by ≥ 2 percentage points.

| Part of the criterion | Result on test | 95% bootstrap range | |
|---|---|---|---|
| Ensemble precision ≥ 0.75 | **0.717** | 0.691 to 0.744 | **not met** |
| Recall gain over XGBoost v2 ≥ 2 points | +16.6 points | +14.3 to +19.1 | met |

Both parts are required. The criterion was fixed on 2026-07-05. That both parts have to hold on test
was written down and committed before the ensemble was scored there (`src/models/ensemble.py`).

**The data missed a target too.** XGBoost v2 has test ROC-AUC 0.9400 and the pre-registered band is
0.85–0.93, so the v2 data is easier than planned. The owner accepted it at CHECKPOINT 3. That is a
waiver, not a pass, and it applies to everything below.

## Comparison

Test set, 7,502 users. Recall and precision are at the threshold with the highest val recall at
precision ≥ 0.75, frozen before test.

| | XGBoost v2 | LSTM v1 | Ensemble v1 |
|---|---|---|---|
| ROC-AUC | 0.9400 | **0.9522** | 0.9519 |
| PR-AUC | 0.6448 | **0.7157** | 0.7097 |
| Recall | 0.603 | 0.768 | **0.769** |
| Precision | 0.711 | 0.720 | 0.717 |

Ensemble score = 0.1 × XGBoost + 0.9 × LSTM. The weight was chosen on val from 0.0, 0.1, …, 1.0.

- **No model holds 0.75 on test.** They mostly flag `about_to_churn` users and cannot tell who in that
  group really churns. The group's churn rate limits the precision: 76.4% in val, 73.5% in test.
- **The ensemble is almost the LSTM.** The two flag differently for 8 test users. The recall difference
  is +0.1 points (95% range −0.2 to +0.4) and the ensemble's PR-AUC is slightly lower.

## Is a 2-point win meaningful?

Not by itself. XGBoost v2 stopped after 9 trees, and changing only its random seed moves the recall by
more than 2 points. Five seeds, fixed before the first LSTM training, val only:

| Val recall at precision ≥ 0.75 | Mean | Range | Std |
|---|---|---|---|
| XGBoost | 0.675 | 0.626–0.717 | 0.038 |
| LSTM | 0.765 | 0.701–0.797 | 0.038 |
| Ensemble | 0.782 | 0.770–0.797 | 0.010 |

- All 4 other XGBoost seeds beat v2 by 2 points or more. v2 is the weakest of the five, so comparing
  with v2 alone overstates the gain.
- The ensemble's lead over XGBoost is larger than the seed variation: 10.7 points on average, 5.3 in the
  worst of the 25 seed combinations.
- Its lead over the LSTM is not: 1.7 points on average, between −2.7 and +9.6.
- The ensemble row is optimistic, because its weight was chosen on the same users. Scored on val users
  not used for the choice, the means are 0.673, 0.726 and 0.776. The ensemble varies least over the
  seeds; one LSTM seed stopped training early and drops to 0.605.

This section explains the result. It does not replace the criterion.

## What the models use (SHAP on XGBoost v2, val)

SHAP splits a score into one contribution per feature. It describes the model, not the cause of churn.

- `disconnect_rate` is the most used feature (19.8% of the total). From 0.5 disconnects per session up, it
  pushes towards churn.
- Low activity in week 8 is the other main signal: `playtime_vs_baseline_last` (17.1%),
  `total_playtime_min_last` (11.5%), `weekly_session_count_last` (7.1%).
- `frame_drop_rate` (11.5%) is a count per session, not a rate, so it partly measures session length.
- Volume and decay features lead as a group (55.1%). Downgrades, tier changes and failed payments are
  close to zero, although the data design calls them strong signals.
- Disconnects, frame drops and bad exits are used a lot but are not necessary: without them, val ROC-AUC
  goes from 0.952 to 0.940.
- Within `about_to_churn` the score is a coin flip (ROC-AUC 0.509).

SHAP was not run on the LSTM or the ensemble. In a side check on val (M6), XGBoost given each week's
values instead of 4-week averages reached the LSTM's mean recall (0.766 and 0.765), so most of the LSTM's
lead comes from its inputs, not from reading the weeks in order.

## Limits

- The data is synthetic. Disconnects rise and activity falls for the same users in the same week because
  the generator does that. None of this is a finding about real players.
- The single models had been scored on this test set before the ensemble. No choice used test, but the
  outcome of both parts was predictable from those scores.
- Only the saved models were compared on test. The other ensemble seeds were scored on val only.
- The scores are not calibrated: do not read them as churn probabilities.

## Reproduce

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace notebooks/phase4_ensemble.ipynb
```

It needs `data/processed/`, `models/xgboost_v2_predictions.parquet` and the five
`models/lstm_v1*_predictions.parquet`, which `phase4_xgboost.ipynb` and `phase4_lstm.ipynb` write.
Details are in `notebooks/phase4_ensemble.ipynb`; the MLflow run is `ensemble_v1`.
