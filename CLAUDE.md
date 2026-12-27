# CLAUDE.md

## Project
GFN Churn Prediction — end-to-end ML pipeline predicting user churn on a cloud gaming platform (modeled after NVIDIA GeForce NOW). Uses synthetic data, PySpark feature engineering, XGBoost + LSTM dual-model, full MLOps on AWS.

## Current Status
- **Phases 1–3** complete and merged to `develop`: data generation (v0.1.0-phase1), PySpark feature engineering (PR #1), dataset construction (PR #2)
- **Phase 4** (model training): closed by the owner at CHECKPOINT 4 (2026-12-26) as **criterion not met**; merged to `develop` on 2026-12-27, not tagged — data hardened to v2 and XGBoost v2 trained (test AUC 0.940; v1 was 0.969), SHAP done, LSTM trained (saved seed: test AUC 0.952, PR-AUC 0.716 against 0.645; five-seed range 0.648–0.716), ensemble built
- The pre-registered M7 criterion was **not met**: ensemble test precision 0.717, needs 0.75 (recall +16.6pp over XGBoost v2, needs 2pp). Never report it as passed — see `docs/phase4_results.md`
- The +16.6pp is the gap between two val-frozen thresholds and moves a lot with the val sample; do not quote it as a stable gain — see "Independent check" in `docs/phase4_results.md`
- `data/processed/` holds `v2.1-feature-fix` (2026-12-26): v2 raw data, same users, labels and splits, two feature bugs fixed. The saved Phase 4 models and notebooks belong to v2; rerunning those notebooks now would overwrite `models/xgboost_v2*` and `lstm_v1*` with v2.1 models — see `configs/data_design.md`, "v2.1"
- **Model comparison** (2026-12-26): on two new test populations the rule fixed in advance recommends the LSTM; XGBoost with the current settings is the weakest. XGBoost on weekly values was not shown to be worse than the LSTM, so never write that it is. Files `models/comparison_v2_1_*`. Those populations have been scored, so do not use them to choose or tune anything — see `docs/model_comparison.md`
- **Full-scale run, M9** (2026-12-27): 200K users, `data_version=v2.1-full`. Spark needs no tuning; four times the users (train and val) raise XGBoost's PR-AUC by 0.023 (95% range 0.014–0.035). Never quote that as the effect of the training users: alone they give +0.016 (0.008–0.024), and about +0.01 on val without early stopping. Its test users have been scored, so do not use them to choose or tune anything. Files `models/xgboost_v2_1_full_*` — see `docs/full_scale_run.md`
- **M11 steps 1–3** (2026-12-27): training smoke test by hand (first run on GitHub passed), drift report, retraining simulation. The rule fixed in advance says to replace the old model, but at its threshold (chosen on all val users) the retrained one finds none of the churners who still play — never quote its PR-AUC (0.856) without that. With the same number of flags it finds more of them than the old model and about as many as a rule without a model, so "finds none" is about the threshold — see "Independent check" in `docs/phase7_retraining.md`. The v2 test users have now been scored on weeks 7–10 / 11–12, so do not use them to choose or tune anything there — see `docs/phase7_drift.md`, `docs/phase7_retraining.md`
- **Known leak, not fixed yet** (2026-12-27): exit type, disconnects, frame drops and average quality of sessions still running at the cutoff include what happened after it (19,267 sessions). Small on val, and the order of the models stays the same. Never write that the features use no future information. Fix it with the next data version — see "Second review" in `docs/model_comparison.md`
- Execution follows `IMPLEMENTATION_PLAN.md` (milestones M1–M11 with user checkpoints); background in `DEVELOPMENT_PLAN.md`
- Known issue: v2 churn rate (13.6%) is inside its 13–18% band, but test AUC (0.9400) **missed** the 0.85–0.93 band. The owner accepted v2 anyway at CHECKPOINT 3 (2026-12-25) and M5–M7 continue on it; never report v2 as having passed — see `configs/data_design.md`, "v2 Hardening"

## Temporal Design
- 12-week data window: 2024-01-01 ~ 2024-03-25 (week numbers everywhere are **1-indexed calendar weeks** — see [configs/temporal_conventions.md](configs/temporal_conventions.md) for the canonical timeline)
- Week 1–4: historical baseline (for trend comparison)
- Week 5–8: observation window (features extracted here; about_to_churn users start to decay in week 6, 7 or 8)
- Week 9–10: prediction window (zero sessions → churn = 1; about_to_churn decay factor 0.00, or 0.15–0.30 for partial churners)
- Week 11–12: buffer for drift monitoring and the retraining simulation
- These are defaults. The windows are parameters (`src/windows.py`): `--obs-start-week` on the feature and the dataset pipeline, the same for both

## Key Files
- `PROJECT_PLAN.md` — phases, progress checklist, architecture decisions
- `IMPLEMENTATION_PLAN.md` — milestone-by-milestone execution plan (follow this when implementing)
- `configs/data_design.md` — **how data was generated**: personas, decay mechanics, causal relationships, noise. Read before modeling.
- `configs/feature_spec.md` — feature definitions and output-format spec
- `notebooks/phase4_xgboost.ipynb` — EDA + XGBoost training + SHAP
- `notebooks/phase4_lstm.ipynb` — LSTM training (five fixed seeds) and comparison with XGBoost v2
- `notebooks/phase4_ensemble.ipynb` — ensemble, five-seed comparison on val, and the M7 criterion on test
- `docs/phase4_results.md` — Phase 4 outcome: comparison table, seed variation, SHAP insights
- `docs/model_comparison_plan.md`, `docs/model_comparison.md` — which model to deploy: rules fixed in advance, and the result
- `docs/full_scale_run.md` — 200K-user run: timings, Spark behavior, whether more data helps
- `docs/phase7_drift.md`, `docs/phase7_retraining.md` — what the drift report finds and misses; old against retrained model
- `notebooks/phase2_feature_engineering_pandas.ipynb` — pandas equivalent of the Spark pipeline, for learning/reference
- `src/data_generation/` — Phase 1 generators (50K users, 3.56M sessions)
- `src/feature_engineering/` — Phase 2 PySpark pipeline (runs in the Spark dev container)
- `src/dataset/` — Phase 3 labels, split, XGBoost/LSTM formatting
- `src/models/` — Phase 4 config, loaders, evaluator, XGBoost, LSTM, ensemble; model comparison; 200K against 50K users (`full_scale.py`); old against retrained model (`retraining.py`)
- `src/windows.py` — window boundaries of the feature and the dataset pipeline (notebooks and `comparison_report.py` have their own copies)
- `src/monitoring/` — Evidently drift report and the study behind `docs/phase7_drift.md`
- `src/evaluation/` — SHAP analysis for the tree models; model comparison report (resampling over users and seeds)
- `data/raw/`, `data/processed/`, `models/` — generated artifacts (gitignored, regenerable)

## Conventions
- **Commits**: conventional commits — `feat/fix/docs/chore/data(scope): message`
- **Branches**: `feature/phase{N}-{description}`, merge to `develop`, then `develop` → `main`
- **Workflow**: notebook-first exploration → extract to `src/` modules
- **Package manager**: uv
- **Feature engineering**: PySpark (Docker Spark cluster in infrastructure/docker/)

## Data Schema (5 tables)
- `users` (50K) — user_id, signup_date, subscription_tier, device_type, region, referral_source, age_group, gender, persona
- `session_logs` (3.56M) — session_id, user_id, game_id, start_time, end_time, stream_resolution, avg_latency_ms, avg_fps, total_frame_drops, disconnect_count, input_lag_ms, avg_bitrate_mbps, avg_jitter_ms, packet_loss_rate, exit_type
- `game_catalog` (200) — game_id, game_title, genre, publisher, popularity_tier, supported_max_resolution
- `subscription_events` (38.5K) — event_id, user_id, event_date, event_type, from_tier, to_tier
- `payments` (239.0K) — payment_id, user_id, payment_date, amount_usd, payment_type, payment_method, status

## Important Notes
- `persona` column in users must be EXCLUDED from model features (data leakage)
- Free tier sessions capped at 60 min in generated data
- Churn decay for about_to_churn users starts at calendar week 6, 7 or 8 (1-indexed) and reaches its final level at week 9 (zero, except for partial churners) — see `configs/temporal_conventions.md`
