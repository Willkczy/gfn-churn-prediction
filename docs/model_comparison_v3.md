# Model Comparison on `v3`: Results

Written 2026-12-29. Models, measures and rule: `docs/model_comparison_plan.md`. Criteria R1–R5, fixed before the data was
built: `tasks/next-data-version/acceptance.md`. The models were frozen in `docs/model_comparison_v3_frozen.json` (commit
`7579a8f`) before the test populations existed, and scored once.

## Outcome

| | Criterion | Result |
|---|---|---|
| R1 | Churn rate in its band | **Met** |
| R2 | ROC-AUC of XGBoost within 0.85–0.93 on both populations | **Missed:** 0.9311 and 0.9365 |
| R3 | Model recommended by the rule | **The populations disagree:** LSTM on 7778, XGBoost on 8773. None is picked |
| R4 | LSTM against XGBoost on weekly values, PR-AUC | **Not separated** |

**The owner uses `v3` all the same (2026-12-29).** The miss of R2 is recorded and waived. A waiver is not a pass. Why it
was missed was not examined.

The Phase 4 criterion stays **not met**; this comparison does not test it.

## Data

`v3` removes the known leak at the cutoff and the known generator bugs, and predicts only users who played in the last two
weeks before the cutoff (`configs/data_design.md`, "v3"). The 50,000 users of seed 42 are the same as in `v2`, but
the sessions and the predicted users differ, so **the numbers here cannot be compared with `docs/model_comparison.md`**.

| | `v3` | 7778 | 8773 |
|---|---|---|---|
| Use | train, val | test | test |
| Generator seed | 42 | 7778 | 8773 |
| Churn, all 50,000 users | 13.56% | 15.85% | 15.99% |
| Predicted users | 48,586 | 47,596 | 47,607 |
| Churn, predicted users | 13.13% | 14.82% | 15.04% |
| Hot weeks | 8, 9 | 2, 4, 6 | 4, 6 |

- **R1:** 13.56% of all users (band 13–18%); 13.12% in train, 13.12% in val, 13.14% in test (band 12–18%).
- Training used 34,009 users. The `v3` test split was never scored.
- **Model seeds:** 42 and 0 to 18, so 20 per model.
- **Test seeds:** nobody chose them. The rule was fixed before it was run: the SHA-256 of the frozen file in `7579a8f`, in
  blocks of 8 hex digits, each modulo 9000 plus 1000; the first two unused numbers.
- Both populations passed all 32 checks of `src.dataset.validate` before scoring.

**Known before scoring:** XGBoost had ROC-AUC 0.957 on val, already above the band. On `v2.1` it had 0.952 on val, then 0.922 and
0.910 on that comparison's test populations, so R2 was open.

## PR-AUC

Mean of 20 seeds; 95% range over test users and seeds.

| | Model | 7778 | 95% range | 8773 | 95% range |
|---|---|---|---|---|---|
| – | Logistic regression | 0.691 | 0.679–0.703 | 0.702 | 0.689–0.715 |
| A | XGBoost | 0.700 | 0.687–0.712 | 0.712 | 0.700–0.725 |
| B | XGBoost, weekly values | 0.709 | 0.696–0.721 | 0.716 | 0.703–0.728 |
| C | LSTM | 0.711 | 0.698–0.724 | 0.717 | 0.704–0.730 |
| D | Ensemble of A and C | 0.705 | 0.692–0.718 | 0.718 | 0.705–0.730 |

The rule takes the first of A, B, C, D whose range of "best minus this model" ends below 0.01.

| Best minus … | 7778 (best: C) | 95% range | 8773 (best: D) | 95% range |
|---|---|---|---|---|
| Logistic regression | +0.0202 | +0.0115 to +0.0288 | +0.0155 | +0.0065 to +0.0243 |
| A | +0.0111 | +0.0010 to +0.0216 | +0.0051 | +0.0014 to **+0.0093** |
| B | +0.0022 | −0.0089 to +0.0135 | +0.0017 | −0.0084 to +0.0119 |
| C | best | | +0.0006 | −0.0066 to +0.0077 |
| D | +0.0054 | −0.0018 to +0.0129 | best | |

- The ranges of the best model against B include 0 on both populations.
- On 8773, A is recommended because D leads it by less than the margin.
- On 7778 the result depends on the seeds: with test users only, B's range ends at +0.0086 and the rule would name B.

**R4, C minus B:** +0.0022 (−0.0089 to +0.0135) on 7778 and +0.0011 (−0.0095 to +0.0120) on 8773. Not separated does
not mean equally good: differences of about 0.01 either way remain possible.

## R5: secondary measures

Not part of the rule. Each cell: 7778 / 8773.

| | ROC-AUC | Recall, top 13.1% flagged | Brier, raw | Brier, calibrated |
|---|---|---|---|---|
| Logistic regression | 0.921 / 0.922 | 0.664 / 0.665 | 0.122 / 0.125 | 0.068 / 0.067 |
| A | 0.931 / 0.936 | 0.670 / 0.667 | 0.111 / 0.107 | 0.064 / 0.063 |
| B | 0.939 / 0.944 | 0.676 / 0.668 | 0.140 / 0.133 | 0.062 / 0.061 |
| C | 0.947 / 0.948 | 0.676 / 0.669 | 0.086 / 0.087 | 0.061 / 0.061 |
| D | 0.935 / 0.940 | 0.674 / 0.670 | 0.105 / 0.102 | 0.063 / 0.062 |
| No model: fewest sessions in weeks 7–8 | 0.801 / 0.800 | 0.322 / 0.316 | – | – |

- **ROC-AUC of A,** the measure of R2: ranges 0.926–0.935 and 0.932–0.940.
- **C is ahead of B in ROC-AUC,** by +0.0087 (+0.0044 to +0.0134) and +0.0043 (+0.0013 to +0.0076). In recall and calibrated
  Brier every range includes 0.
- **Without a model:** PR-AUC 0.329 and 0.330, far below every model.
- B's raw scores are worse than giving everybody the train churn rate (0.127 / 0.128).

### Inside `about_to_churn`

78.3% and 78.6% of this group churn, and it holds 77.9% and 78.4% of the predicted users who churn. Every
model finds the group (ROC-AUC at least 0.992). **Inside it, no model was shown to rank churners above the others:** no range
lies wholly above 0.5. That of the LSTM on 7778 lies wholly below it.

| ROC-AUC inside the group | 7778 | 95% range | 8773 | 95% range |
|---|---|---|---|---|
| Logistic regression | 0.489 | 0.473–0.505 | 0.508 | 0.492–0.524 |
| A | 0.486 | 0.472–0.501 | 0.497 | 0.481–0.511 |
| B | 0.489 | 0.476–0.503 | 0.494 | 0.481–0.507 |
| C | 0.473 | 0.457–0.489 | 0.484 | 0.466–0.500 |
| D | 0.485 | 0.470–0.500 | 0.496 | 0.481–0.511 |
| No model: fewest sessions in weeks 7–8 | 0.547 | 0.531–0.563 | 0.551 | 0.535–0.567 |

Two counts without a model score higher here: fewest sessions in weeks 7–8, with both ranges above 0.5, and fewest in weeks 1–4,
with 0.566 and 0.581 (no range computed). Session counts of both periods also enter the
models, the early ones through the baseline ratios; how they are used was not examined. Knowing only the persona, which no model may see, gives PR-AUC 0.686 and 0.691.

## Recomputation

Another model recomputed the results with its own code: labels from the raw sessions, ensemble scores, all measures, ranges,
recommendations and references. Means agree to rounding. Range ends agree within 0.002, with 3,072 resamples instead of 10,000.
The closest call, A on 8773, ends at 0.0095 there and 0.0093 here.

**It did not check** the training, the calibration fit, how the split was made, or how the models produced their scores.

## Limits

- **Training stops early in many runs.** The LSTM's best epoch is the first in 12 of 20 seeds. The ensemble is XGBoost alone
  (weight 1.0) in 10 of 20.
- Week 8 is hot only in the training data. Its effect was not isolated.
- All fixes were made at once; what each one changed is unknown.
- Both populations test the same trained models. The ranges do not cover another draw of training users.
- Limits of the data: `configs/data_design.md`, "Known limits". It is synthetic, so nothing here is about real players.
- 7778 and 8773 are used up. Phase 4, the drift report, the retraining simulation and the 200K run belong to `v2`/`v2.1` and
  were not repeated.

## Reproduce

`v3` is in `scratch/v3/`, the populations in `scratch/v3_holdout/`, the models and scores in `models/comparison_v3_*`. All on the
owner's Mac, not in git. Set `OMP_NUM_THREADS=1`.

```bash
# The tables, from the saved scores. Rewrites models/comparison_v3_results.json
uv run python -m src.evaluation.comparison_report --comparison v3 --data-dir scratch/v3 \
  --holdout-dir scratch/v3_holdout --holdout-seeds 7778 8773

# The data again. Seed 42 is v3
for s in 42 7778 8773; do
  B=scratch/repeat_data/seed_$s
  uv run python -m src.data_generation.run_all --scale small --seed $s --output-dir $B/raw
  # here: the Spark command of AGENTS.md, "Features of 50,000 users", with <build> = $B
  uv run python -m src.dataset.pipeline --raw-dir $B/raw --processed-dir $B/processed
done

# Training and scoring again. Stop if a validation fails
uv run python -m src.models.comparison train --comparison v3 --data-dir scratch/repeat_data/seed_42 \
  --output-dir scratch/repeat_v3
for s in 7778 8773; do
  B=scratch/repeat_data/seed_$s
  uv run python -m src.dataset.validate --raw-dir $B/raw --processed-dir $B/processed
done
uv run python -m src.models.comparison score --comparison v3 --holdout-dir scratch/repeat_data \
  --holdout-seeds 7778 8773 --output-dir scratch/repeat_v3
uv run python -m src.evaluation.comparison_report --comparison v3 --data-dir scratch/repeat_data/seed_42 \
  --holdout-dir scratch/repeat_data --holdout-seeds 7778 8773 --output-dir scratch/repeat_v3
```

A repeat of the training was not tried.
