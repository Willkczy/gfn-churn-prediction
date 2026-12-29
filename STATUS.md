# Status

> One page: where the project stands, what is next, what waits for the owner. The coordinator updates it at every
> checkpoint. A new session that reads only this file must be able to continue. History belongs in `PROJECT_PLAN.md`.

*Last updated: 2026-12-29*

## Now
- **Milestone "next data version" (`v3`) is finished and merged to `develop`** (PR #17). Nothing is running.
  - `v3` is the project's data version by the owner's decision of 2026-12-29, **although it missed its AUC band**: ROC-AUC of XGBoost
    0.9311 and 0.9365 on two new populations, band 0.85–0.93. The miss is waived; a waiver is not a pass. The churn bands are met.
  - The two populations recommend different models (LSTM and XGBoost), so none is picked. In PR-AUC, the LSTM and XGBoost on weekly
    values are not separated.
  - Results: `docs/model_comparison_v3.md`. Criteria, decisions and history: `tasks/next-data-version/`.
- **Where the data is,** on the owner's Mac and not in git: `v3` in `scratch/v3/`, the two used-up test populations in
  `scratch/v3_holdout/`, the models and scores in `models/comparison_v3_*`. `data/raw/` and `data/processed/` still hold `v2` and
  `v2.1`, so the `data` tests need `GFN_DATA_DIR=scratch/v3`. The saved Phase 4 models (`models/xgboost_v2*`, `lstm_v1*`) belong to `v2`.
- Everything through PR #18 is merged to `develop`. No tag since Phase 1; `main` still holds only the initial project structure.
- **Worktrees:** all of the milestone are removed, their branches are kept. Small files that existed only there are in
  `scratch/v3_checks/leftovers/`. From now on the coordinator removes finished worktrees at fixed points (PR #18,
  `agents/coordinator.md`, "Remove finished worktrees").

| Milestone | State |
|---|---|
| Phases 1–3, M1–M3, M8 | Done |
| M4 data v2 | Done. AUC band **missed**, waived by the owner |
| M5–M7 Phase 4 | Closed 2026-12-26, criterion **not met** |
| Model comparison on `v2.1` | Done. The rule recommends the LSTM; not shown to beat XGBoost on weekly values |
| Data `v3` and the comparison on it | Done 2026-12-29. AUC band **missed**, waived by the owner. The populations disagree, no model is picked |
| M9 200K users | Done |
| M10 AWS | **On hold** by the owner since 2026-12-26 |
| M11 MLOps | Steps 1–3 done. Step 4 (CloudWatch) needs M10. Step 5 (README overhaul) is not approved |

## Next
The owner decides what comes next; see below. Known and not fixed in `v3`:
`configs/data_design.md`, "Known limits". A comment in `src/feature_engineering/engagement_decay.py:87` says that hot weeks wash out of the
`vs_baseline` features; they do not.

## Waiting for the owner
0. **`v3`:** does it replace the data in `data/raw/` and `data/processed/`, with the old data kept in another folder?
1. **M10:** which model, now that no single one is recommended on `v3`; account, region, budget, batch or real-time (CHECKPOINT 5). Its text still says to deploy XGBoost v2, which
   the model comparison does not support.
2. **Smaller:** nightly schedule for the training smoke test; `develop` → `main`; the tag `v0.4.0-phase4`.
