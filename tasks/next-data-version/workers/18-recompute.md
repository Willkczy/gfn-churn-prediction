Recompute every number of the comparison on data version `v3` with **your own code**. The five models were frozen and then scored once on two new test populations. You check whether the results file follows from the saved scores and the raw data, by the rules that were fixed before.

**Read:** `docs/model_comparison_plan.md` (measures, ranges, recommendation rule, group analysis); "Results" in `tasks/next-data-version/acceptance.md`; "Comparison" and "Seeds" in `tasks/next-data-version/spec.md`. Different from the plan: 20 seeds (42 and 0–18), only the predicted users of each population (a session starting in 2024-02-12 to 2024-02-25), and one more reference, "fewest sessions in weeks 7–8".

**Do not import** `src/models/`, `src/evaluation/` or `src/dataset/`, and do not copy code from there. Look at them only to settle what a field of the results file means, and say when you did. Do not read `log.md` or `workers/`.

**Data,** all read-only, in `/Users/willkczy/Projects/gfn-churn-prediction`:
| What | Where |
|---|---|
| Results file to check | `models/comparison_v3_results.json` |
| Saved scores of all models and seeds | `models/comparison_v3_predictions_8773.parquet`, `…_7778.parquet`, `…_val.parquet` |
| Frozen choices (weights, calibration, seeds) | `docs/model_comparison_v3_frozen.json`, commit `7579a8f` |
| Raw data of the populations | `scratch/v3_holdout/seed_8773/raw`, `seed_7778/raw` |
| Training data | `scratch/v3/raw`, `scratch/v3/processed` |

**Check for each population:**
1. The scored users are exactly the predicted users, and their labels are right, both counted from the raw sessions. Number of users and churn rate.
2. The ensemble scores follow from the scores of XGBoost and the LSTM with the frozen weights.
3. All measures of all five models: mean over the 20 seeds, PR-AUC, ROC-AUC, recall at the fixed share, Brier score raw and calibrated.
4. The 95% ranges of the differences, with your own resampling (10,000, or fewer if you say so). They may differ from the file by up to 0.004.
5. The best model and the recommendation by the rule, at margin 0.01.
6. The analysis inside `about_to_churn` and all references, the score without a model included.

**Then the three questions of the acceptance criteria:**
- **R2:** mean ROC-AUC of XGBoost (`xgb`) over the 20 seeds in each population, with four decimals. Is it in 0.85–0.93 in **both**?
- **R3:** the recommended model in each population. Do they agree?
- **R4:** PR-AUC of the LSTM minus XGBoost on weekly values, with its 95% range in each population. "Separated" only if the range excludes 0 on the same side in both.

**You may write** only in `scratch/` of your worktree. No training, no new population, no change to any project file.
**Speed:** compute with numpy arrays, split independent parts and run up to 4 of them at the same time, with `OMP_NUM_THREADS=1`.

**Report,** at most 350 words, in `scratch/recompute.md`: a table with the numbers of points 1–6 as equal, different (both values), or not reproducible, with the largest difference; the answers to R2, R3 and R4; how to run your code; what you did not check. A difference is a finding: give both values and, if you can, the reason.
