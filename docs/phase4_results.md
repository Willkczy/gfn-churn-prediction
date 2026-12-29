# Phase 4 Results

XGBoost v2, an LSTM, and their weighted average, on the hardened synthetic data (v2).
Written 2026-12-25. CHECKPOINT 4 (2026-12-26): the owner closed Phase 4 as **criterion not met**. Nothing
below was changed by that decision.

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
| ROC-AUC | 0.9400 | 0.9522 | 0.9519 |
| PR-AUC | 0.6448 | 0.7157 | 0.7097 |
| Recall | 0.603 | 0.768 | 0.769 |
| Precision | 0.711 | 0.720 | 0.717 |

Ensemble score = 0.1 × XGBoost + 0.9 × LSTM. The weight was chosen on val from 0.0, 0.1, …, 1.0.

No cell is marked as best: the LSTM and ensemble columns differ by less than their noise (recall by
one user). `lstm_v1` is one of five seeds and the one with the highest test PR-AUC. On test the five
range over ROC-AUC 0.945–0.953, PR-AUC 0.648–0.716 (mean 0.699) and recall 0.683–0.780 (mean 0.748),
from `notebooks/phase4_lstm.ipynb`. All five are above XGBoost v2, the weakest (seed 0) by 0.003
PR-AUC and 8.0 recall points.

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

## Independent check (2026-12-25)

A second session recomputed this page from the saved prediction files with separate code, refitted the
XGBoost seeds and retrained the five LSTMs. Every number above reproduces (the LSTM predictions bit for
bit). Weights, thresholds, early stopping and the LSTM scaler use train and val only. **The outcome
stands**: no weight from 0.0 to 1.0 and no LSTM seed holds 0.75 on test. Scripts and output are in
`scratch/verify7/` (local, not committed). Four statements above say more than the numbers carry:

- **The ranges under "Outcome" cover the draw of test users only**, with the thresholds held fixed. The
  thresholds are the fragile part. Every model's precision is flat at the churn rate of
  `about_to_churn` (val 76.4%, all 50,000 users 75.0%), so "highest recall with precision ≥ 0.75" sits
  on an edge. Resampling the val users moves XGBoost v2's val recall between 0.00 and 0.77 and the
  LSTM's between 0.30 and 0.82 (95% ranges; std 0.17 and 0.16). On five held-out folds of train the
  same XGBoost scores between 0.00 and 0.67, and at most 0.05 in the two folds where the group churns
  least (73.8% and 74.3%). The seed table holds the val users fixed and shows a std of 0.04.
- **So +16.6 points is the gap between two frozen thresholds, not a stable estimate.** On val, the
  LSTM's lead over XGBoost v2 (+15.9) has a resampling range of −25 to +36 points; for the five-seed
  mean lead it is −22 to +28. The ensemble's five-seed lead over XGBoost ranges from −3 to +34. What does
  not depend on a threshold is steadier: all five LSTM seeds have higher test ROC-AUC and PR-AUC than
  XGBoost v2, four of them clearly.
- **About half of the 3-point precision miss is the draw of the test split.** The group churns 73.5% in
  test, about one standard deviation below the all-user rate. At 75.0% the three models would have a
  test precision of 0.73–0.74: still below 0.75, by 1–2 points.
- **"Cannot tell who in that group really churns" describes these models, not the data.** Group members
  with at most 2 sessions a week in weeks 1–4 churn 87% of the time, the others 73% (train; val 87%
  and 75%). XGBoost fitted inside the group reaches ROC-AUC 0.53 on val. The saved models do not use
  this (0.51–0.53 on val; XGBoost v2 0.44 on test), and XGBoost with 100 or 300 trees does not either
  (0.50, 0.49). Whether it could lift precision past 0.75 was not tried; it would be a new iteration
  after the test scores were seen.

The check read the test predictions and labels again, for the numbers above. It selected nothing.

## Reproduce

**The criterion, from the saved scores** (`models/xgboost_v2_predictions.parquet` and
`models/lstm_v1_predictions.parquet`). Nothing is trained or written:

```bash
uv run python - <<'EOF'
from src.models.ensemble import blend, check_criterion, load_aligned_predictions, search_weight
from src.models.evaluate import compute_metrics, recall_at_precision

scores = load_aligned_predictions("xgboost_v2", "lstm_v1")
val, test = (scores[scores["split"] == s] for s in ("val", "test"))
w, threshold, _ = search_weight(val["y_true"], val["p_xgb"], val["p_lstm"])
_, xgb_threshold = recall_at_precision(val["y_true"], val["p_xgb"], 0.75)
ensemble = compute_metrics(test["y_true"], blend(test["p_xgb"], test["p_lstm"], w), threshold)
xgboost = compute_metrics(test["y_true"], test["p_xgb"], xgb_threshold)
print(w, threshold, check_criterion(ensemble, xgboost), sep="\n")
EOF
```

**Do not run the Phase 4 notebooks on the current data.** `data/` holds `v3` since 2026-12-29, and these results
belong to v2. `phase4_ensemble.ipynb` trains XGBoost again and stops because the scores differ from the saved ones.
`phase4_xgboost.ipynb` and `phase4_lstm.ipynb` would overwrite the saved v2 models.

To run them as they were, use a separate clone at commit `81f4435`: copy the raw data of v2 (`scratch/v2.1/raw/`) into its `data/raw/`, build the
weekly features in the Spark container, then run `src.dataset.pipeline` and the three notebooks. This was not tried again
for this page, and on another machine the check for identical scores in `phase4_ensemble.ipynb` can fail.
Details are in `notebooks/phase4_ensemble.ipynb`; the MLflow run is `ensemble_v1`.
