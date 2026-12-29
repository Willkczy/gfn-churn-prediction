# Model Comparison Results

Written 2026-12-26. The rules were fixed beforehand in `docs/model_comparison_plan.md` (commit `86d2c36`); the
trained models were frozen in `docs/model_comparison_frozen.json` (`8a92bc4`) before the new test data was
scored, once.

This is about which model to deploy later. The Phase 4 criterion stays **not met**.

## Outcome

**The rule recommends C, the LSTM, on both new test populations.**

| | Population 1001 | Population 1002 |
|---|---|---|
| Best model | D (ensemble) | C (LSTM) |
| **Recommended** | **C (LSTM)** | **C (LSTM)** |

- **The ensemble adds nothing.** C and D differ by 0.0002 in PR-AUC, once in each direction.
- **B, XGBoost on weekly values, was not shown to be good enough.** It is 0.012 and 0.014 behind the best
  model, and the range reaches 0.03. It is also not shown to be worse: both ranges include 0.
- **So B and C were not separated.** With five seeds the rule in practice picks the model with the highest mean; see
  "Independent check".
- **A, XGBoost with the current settings, is the weakest.** It is even behind logistic regression in PR-AUC on both
  populations; on 1002 the whole range is below 0. A is five models retrained on v2.1. The file the deployment
  plan (M10) names, `xgboost_v2.json`, is the same kind of model trained before the feature fix; it was not scored here.

**The data missed a target.** v2 has test ROC-AUC 0.9400, above its 0.85–0.93 band. The owner waived that; it
did not pass. The waiver covers v2.1 and everything on this page.

## PR-AUC

50,000 new users per population, mean of five seeds.

| | Model | 1001 | five seeds | 1002 | five seeds |
|---|---|---|---|---|---|
| – | Logistic regression | 0.694 | no variation | 0.695 | no variation |
| A | XGBoost | 0.685 | 0.664–0.728 | 0.669 | 0.641–0.714 |
| B | XGBoost, weekly values | 0.731 | 0.710–0.739 | 0.719 | 0.696–0.726 |
| C | LSTM | 0.742 | 0.708–0.756 | 0.733 | 0.702–0.745 |
| D | Ensemble of A and C | 0.742 | 0.718–0.751 | 0.732 | 0.711–0.741 |

The rule asks for the simplest candidate whose range of "best minus this model" ends below 0.01.

| Best minus … | 1001 (best: D) | 95% range | 1002 (best: C) | 95% range | |
|---|---|---|---|---|---|
| A | +0.058 | +0.023 to +0.081 | +0.064 | +0.036 to +0.088 | no |
| B | +0.012 | −0.004 to +0.027 | +0.014 | −0.005 to +0.031 | no |
| **C** | +0.000 | −0.006 to **+0.006** | best | | **yes** |
| D | best | | +0.000 | −0.006 to +0.006 | not needed |
| Logistic regression | +0.048 | +0.035 to +0.061 | +0.038 | +0.021 to +0.052 | not a candidate |

With test users only, or with the same seeds for all models, the ranges change but the recommendation does not. For
"best minus B" they are +0.006 to +0.017 and +0.008 to +0.020 with test users only, and −0.007 to +0.029 and −0.007
to +0.033 with the same seeds.

**Reference:** knowing only each user's persona, which no model may see, gives a PR-AUC of 0.690 and 0.689. Logistic
regression is about there, A is below it, and the best model is about 0.05 above it.

## Secondary measures

They do not count for the recommendation.

| | ROC-AUC | | Recall, top 13.6% flagged | | Brier, raw | | Brier, calibrated | |
|---|---|---|---|---|---|---|---|---|
| | 1001 | 1002 | 1001 | 1002 | 1001 | 1002 | 1001 | 1002 |
| Logistic regression | 0.918 | 0.917 | 0.659 | 0.659 | 0.144 | 0.140 | 0.071 | 0.072 |
| A | 0.922 | 0.910 | 0.653 | 0.642 | 0.166 | 0.173 | 0.073 | 0.077 |
| B | 0.946 | 0.945 | 0.678 | 0.671 | 0.115 | 0.114 | 0.062 | 0.063 |
| C | 0.950 | 0.948 | 0.677 | 0.672 | 0.090 | 0.090 | 0.062 | 0.063 |
| D | 0.949 | 0.947 | 0.681 | 0.677 | 0.093 | 0.094 | 0.062 | 0.063 |

- **No difference between B and C is shown here.** Every range of C minus B includes 0.
- Recall can reach at most 0.88, because 13.6% are flagged and 15.5% churn. D is ahead of C by 0.4 and 0.5 points;
  the ranges just exclude 0.
- **Raw scores are not probabilities.** Those of A and logistic regression are worse than giving everybody the
  train churn rate (0.131). After calibration on val every model is far better than that.

## Can the models tell who in `about_to_churn` really leaves?

**No.** They find the group and miss the rest. A model would need a range entirely above 0.5.

| ROC-AUC | Finds the group, 1001 / 1002 | Churners inside it, 1001 | 95% range | Churners inside it, 1002 | 95% range |
|---|---|---|---|---|---|
| Logistic regression | 0.990 / 0.990 | 0.497 | 0.481–0.513 | 0.495 | 0.479–0.511 |
| A | 0.989 / 0.987 | 0.474 | 0.457–0.492 | 0.471 | 0.457–0.486 |
| B | 0.996 / 0.995 | 0.495 | 0.480–0.509 | 0.464 | 0.449–0.480 |
| C | 0.994 / 0.994 | 0.519 | 0.488–0.545 | 0.499 | 0.471–0.523 |
| D | 0.995 / 0.996 | 0.509 | 0.484–0.530 | 0.490 | 0.468–0.510 |

79–80% of the group churn: every full churner, and 30% of the partial ones, who only play less. The two kinds
look the same in weeks 5–8, and no model separates them (0.49–0.51).

**There is a signal, and it is hardly used.** Users who played less in weeks 1–4 churn more often: 94–95% with at most 2 sessions
a week, 74–76% with more than 6. That number alone gives 0.588 and 0.576 inside the group. No model gets it as a
feature. A, B and logistic regression rank the wrong way, higher for users who played more (rank correlation +0.13 to
+0.27). The LSTM leans slightly the right way on average (−0.14 and −0.12), but one of its five seeds does not.

## Why A falls behind

Looked at after the scores were known. These are explanations, not tested claims.

- **The new populations are another period.** Week 8, the last week the models see, was a "hot event" week in
  train and val and is a normal week in both new populations. ROC-AUC falls from 0.952 on val to 0.922 and 0.910 for A and
  from 0.946 to about 0.918 for logistic regression, but only from 0.957 to about 0.949 for the LSTM. No
  population with the same hot weeks was scored, so the cause is not isolated.
- **Early stopping ends too soon in many runs, and that is most of the seed variation.** Four of five A models
  have 9–17 trees; the one with 73 scores 0.728 and 0.714, close to B. The weakest B has 7 trees, the weakest LSTM
  stopped after its first epoch. More trees might bring A close to B. Trying it needs new test data, because
  these two populations have now been seen.

## Independent check (2026-12-27)

A second session tried to refute this page. The recommendation stands. Every table and range reproduces with separate
code, all 25 models retrain bit for bit, and the features do not change when every session, payment and event that
*starts* after the cutoff is deleted from the raw data. (That test misses sessions running across the cutoff; see
"Second review".) The rules, the settings and the results are unchanged. It narrows what the result means:

- **"The rule recommends the LSTM" means little more than "the LSTM has the highest mean".** Seeds alone push the upper
  end of B's range 0.016–0.018 above its mean difference. To end below 0.01, B would have had to be the best model
  itself. Only C and D share seeds, so only that pair has a narrow range. The plan's limits mention the tendency, not how strong
  it is here.
- **The two populations are not two independent confirmations.** They score the same 25 trained models. The second one
  rules out luck with the test users, not luck with the five training runs, and that is what leaves B and C open:
  with test users only, C's lead excludes 0. The LSTM is ahead in 20 and 21 of the 25 pairs of one LSTM and one B; every
  pair it loses has the LSTM that stopped after its first epoch (seed 0).
- **What would separate B and C:** roughly 20 seeds each and a new population (an estimate from the spread of five seeds).

## Second review (2026-12-27)

A review by another model (Codex) recomputed every table here with its own code and confirmed them. It found one real
error in the features, which all five models share:

**The features know a little of the future.** 19,267 sessions of 13,855 users were still running at the cutoff,
2024-02-26 00:00. Their length is cut there, but their exit type, disconnects, frame drops and average quality are
values for the whole session, so they include what happened after the cutoff. 4,827 of these sessions ended abnormally.
`configs/temporal_conventions.md` listed this as a known limit, but this page did not, and claimed more than was tested.

How much it matters, checked on **val only**: the eight quality columns of week 8 were rebuilt from the sessions that
had ended by the cutoff, and the models were trained again on both versions (same settings and seeds, on a Mac).

| Val PR-AUC, mean of five seeds (lowest–highest) | As used here | Without the unfinished sessions |
|---|---|---|
| Logistic regression | 0.700 | 0.699 |
| A, XGBoost | 0.706 (0.702–0.712) | 0.705 (0.699–0.713) |
| B, XGBoost on weekly values | 0.726 (0.711–0.733) | 0.721 (0.711–0.730) |
| **C, LSTM** | **0.736** (0.708–0.749) | **0.729** (0.707–0.746) |

The order stays the same and the changes are smaller than the spread between seeds. The two test populations were not scored
again, so their numbers above still contain the error. It is not fixed yet: that changes the features, so it needs a new
data version, and all models have to be trained again.

## Limits

- The features contain some information from after the cutoff; see "Second review".
- Everything in the plan's "Limits known in advance" applies. The LSTM still gets the misleading fill values, so
  C and D may be slightly underestimated.
- One draw of training users and one training period. The ranges do not cover another one.
- Synthetic data: the result is about this generator, not about real players.
- The two populations are used up. The next choice between models needs new ones.

## Reproduce

This page is about `v2.1`. Since 2026-12-29 `data/` holds `v3`, so set `GFN_DATA_DIR=scratch/v2.1` for the commands below. Without it,
`train` and the report stop, because the data does not match.

**The tables, from the saved scores.** Needs `models/comparison_v2_1_*` and the populations, built with the commands in the
plan. No model is trained:

```bash
uv run python -m src.evaluation.comparison_report           # about 6 minutes
uv run python -m src.evaluation.comparison_report --log     # MLflow
```

**The whole comparison again,** in a folder of its own. Without `--output-dir`, `train` stops in every clone, because
the frozen choices of this comparison are in git (`docs/model_comparison_frozen.json`):

```bash
uv run python -m src.models.comparison train --output-dir scratch/repeat
uv run python -m src.models.comparison score --output-dir scratch/repeat
uv run python -m src.evaluation.comparison_report --output-dir scratch/repeat
```

On the machine of the first run the models come out bit for bit the same. On another one they do not: on a Mac, A has a mean
val PR-AUC of 0.706 instead of 0.709 and B 0.726 instead of 0.727, with the same data, code and package versions. The cause was not
isolated. On macOS, set `OMP_NUM_THREADS=1`; otherwise loading XGBoost and PyTorch together can crash.

Files: `models/comparison_v2_1_*`. MLflow: 26 runs with the tag `role=model-comparison`.
