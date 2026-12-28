# Status

> One page: where the project stands, what is next, what waits for the owner. The coordinator updates it at every
> checkpoint. A new session that reads only this file must be able to continue. History belongs in `PROJECT_PLAN.md`.

*Last updated: 2026-12-28*

## Now
- **No milestone is running.** Everything through PR #15 is merged to `develop`. No tag since Phase 1; `main` still holds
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

## Next (proposed, not approved)
**Next data version.** One new version that fixes everything known at once, because every fix means training all models
again and new test users:
1. The leak: quality columns of the 19,267 sessions still running at the cutoff (`configs/temporal_conventions.md` §2,
   `docs/model_comparison.md`, "Second review").
2. Generator: nobody skips the third payment, some downgrades are dated before their upgrade
   (`configs/data_design.md`, "Two rules that do not work as intended"), and the order of generated sessions
   (`PROJECT_PLAN.md`, decision log 2026-12-27, second review).
3. Perhaps a new prediction target, see the first decision below.

Start it with a new coordinator session: `agents/README.md`.

## Waiting for the owner
1. **Who is predicted?** All users, as now, or only users who still played recently. It changes the task, so results
   would not be comparable with today's (`docs/phase7_retraining.md`, "Before this can be a real retraining process").
2. **Order:** next data version before M10, or M10 first with the known leak.
3. **M10:** account, region, budget, batch or real-time (CHECKPOINT 5). Its text still says to deploy XGBoost v2, which
   the model comparison does not support.
4. **Smaller:** nightly schedule for the training smoke test; `develop` → `main`; the tag `v0.4.0-phase4`.
