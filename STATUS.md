# Status

> One page: where the project stands, what is next, what waits for the owner. The coordinator updates it at every
> checkpoint. A new session that reads only this file must be able to continue. History belongs in `PROJECT_PLAN.md`.

*Last updated: 2026-12-28*

## Now
- **Milestone "next data version" (`v3`): scored once, R2 missed.** ROC-AUC of XGBoost 0.9311 and 0.9365 on the two new populations, band
  0.85–0.93. The two populations recommend different models (LSTM and XGBoost), so none is picked. LSTM and XGBoost on weekly
  values are not separated. R1 is met. Another model recomputed all numbers
  with its own code: equal (step 8). The owner decided on 2026-12-29 to use `v3` with
  the miss recorded; a waiver is not a pass. The write-up (step 9) is running.
  Branch `feature/next-data-version`, not pushed. Dataset in `scratch/v3/`, populations in `scratch/v3_holdout/` (seeds 8773 and
  7778), models and results in `models/comparison_v3_*`, frozen choices in `docs/model_comparison_v3_frozen.json`. Criteria,
  decisions and results: `tasks/next-data-version/`.
- Everything through PR #16 is merged to `develop`. No tag since Phase 1; `main` still holds
  only the initial project structure.
- **Current data:** `data/processed/` holds `v2.1-feature-fix`, built from the v2 raw data. The saved Phase 4 models
  (`models/xgboost_v2*`, `lstm_v1*`) belong to `v2`.

| Milestone | State |
|---|---|
| Phases 1–3, M1–M3, M8 | Done |
| M4 data v2 | Done. AUC band **missed**, waived by the owner |
| M5–M7 Phase 4 | Closed 2026-12-26, criterion **not met** |
| Model comparison | Done. The rule recommends the LSTM; not shown to beat XGBoost on weekly values |
| M9 200K users | Done |
| M10 AWS | **On hold** by the owner since 2026-12-26 |
| M11 MLOps | Steps 1–3 done. Step 4 (CloudWatch) needs M10. Step 5 (README overhaul) is not approved |

## Next
**Next data version** (running, see above). One new version that fixes everything known at once, because every fix means training all models
again and new test users:
1. The leak: quality columns of the 19,267 sessions still running at the cutoff (`configs/temporal_conventions.md` §2,
   `docs/model_comparison.md`, "Second review").
2. Generator: nobody skips the third payment, some downgrades are dated before their upgrade
   (`configs/data_design.md`, "Two rules that do not work as intended"), and the order of generated sessions
   (`PROJECT_PLAN.md`, decision log 2026-12-27, second review).
3. New prediction target: only users with a session in weeks 7–8 (owner, 2026-12-28).
4. Found on 2026-12-28 and added by the owner: events dated after a cancel, overlapping sessions, refunds without a date.

How to continue: `agents/coordinator.md`, from the step named under "Now".

## Waiting for the owner
0. **Next data version:** nothing now. Next: the PR to `develop`.
1. **M10,** after the next data version: account, region, budget, batch or real-time (CHECKPOINT 5). Its text still says to deploy XGBoost v2, which
   the model comparison does not support.
2. **Smaller:** nightly schedule for the training smoke test; `develop` → `main`; the tag `v0.4.0-phase4`.
