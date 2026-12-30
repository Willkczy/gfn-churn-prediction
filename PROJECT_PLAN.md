# GFN Churn Prediction — Project Plan

> **Purpose**: Track project phases, progress, and key decisions. For where things stand now, see `STATUS.md`. For rules and data schemas, see `AGENTS.md`. For feature definitions, see `configs/feature_spec.md`. For generation logic, see `src/data_generation/`.

---

## 1. Project Overview

**Goal**: Build an end-to-end ML pipeline using synthetic data that mimics GFN (cloud gaming) user behavior, predicting which users will churn. Pipeline spans from data generation to full MLOps on AWS.

**Key Targets**:
- Dual-model: XGBoost (interpretability) + LSTM (sequential patterns)
- Pre-registered ensemble success criterion: at precision ≥ 0.75 on test (threshold frozen on val), ensemble recall ≥ XGBoost recall + 2pp. (Replaced the original "AUC ≥ 0.89" target on 2026-07-05 — XGBoost alone hit 0.969 test AUC, so raw AUC no longer discriminates; see decision log.)
- 42 engineered features (flat) / 38 weekly features (sequential) from 3.55M+ session logs
- SHAP-based feature importance for retention insights
- Full MLOps: CI/CD, monitoring, drift detection, auto-retraining

**Temporal Design** (week numbers are 1-indexed calendar weeks — see [configs/temporal_conventions.md](configs/temporal_conventions.md)):
- 12-week window: 2024-01-01 ~ 2024-03-25
- Week 1–4: historical baseline | Week 5–8: observation (features) | Week 9–10: prediction (churn label) | Week 11–12: buffer
- About_to_churn decay: starts in week 6, 7 or 8, 0.25 less per week, but for partial churners never below their floor of 0.15–0.30; from week 9 zero, or that floor

---

## 2. Project Phases & Timeline

| Phase | Description | Est. Duration |
|---|---|---|
| Phase 1 | Synthetic data generation | 2–3 days |
| Phase 2 | Feature engineering (PySpark) | 3–4 days |
| Phase 3 | Dataset construction (labeling, split, formatting) | 1–2 days |
| Phase 4 | Model training (XGBoost + LSTM + Ensemble) | 4–5 days |
| Phase 5 | Experiment tracking (MLflow) | 1 day |
| Phase 6 | AWS deployment (SageMaker, S3, ECR) | 3–4 days |
| Phase 7 | MLOps (CI/CD, monitoring, retraining) | 4–5 days |

**Total**: ~3–4 weeks

---

## 3. Current Progress

- [x] Project planning & schema design
- [x] Phase 1: Synthetic data generation ✅ (v0.1.0-phase1)
  - [x] Environment setup (uv, git repo, folder structure, branching)
  - [x] `generate_game_catalog.py` — 200 games, 8 genres, popularity power law
  - [x] `generate_users.py` — 50K users (small), 4 personas, persona-based tier assignment, Taiwan counties as regions
  - [x] `generate_session_logs.py` — 3.55M sessions (98.5 MB) with:
    - Persona-based behavior profiles (session frequency, duration, quality)
    - Churn decay logic (about_to_churn: weeks 6–9 progressive decline; calendar-week-indexed — see configs/temporal_conventions.md)
    - Dynamic causal: poor quality → session cut short + forced exit type
    - Dynamic causal: bad experience → 35% chance to skip next session
    - Hot event weeks: 2-3 random weeks with 1.3-1.8x activity boost
    - Noise injection: AFK outliers (2%), latency spikes (3%), late night sessions (1%)
    - Free tier 60-min session cap
    - Game selection weighted by popularity tier (S=10x, A=5x, B=2x, C=1x)
  - [x] `generate_subscription_events.py` — 38.7K events, persona-based temporal patterns (cancel/downgrade late-weighted for churn users)
  - [x] `generate_payments.py` — 238.9K payments, 3 types (subscription/day_pass/in_app), churn users: 10% failed + 8% refund rate
  - [x] `run_all.py` — unified entry point, supports SCALE and SEED env vars
  - [ ] Data validation & EDA notebook (optional, can do in Phase 2)
- [x] Phase 2: Feature engineering (PySpark) ✅ (PR #1 → develop)
  - [x] Dev environment setup: Docker Compose Spark cluster integrated into project (.devcontainer + infrastructure/docker)
  - [x] Session pattern features (weekly_session_count, avg_session_duration, total_playtime, session_regularity, peak_hour_ratio, weekend_ratio)
  - [x] Engagement decay features (session_count_wow_change, playtime_wow_change, longest_inactive_days, baseline ratios, rolling slope)
  - [x] Streaming quality features (avg_latency, avg_fps, frame_drop_rate, disconnect_rate, avg_bitrate, avg_jitter, packet_loss_avg, crash_exit_ratio)
  - [x] Game diversity features (unique_games_played, genre_entropy, new_game_trial_rate, top_game_concentration)
  - [x] Playtime volatility features (daily_playtime_std, daily_playtime_cv, session_duration_std)
  - [x] Payment & subscription features (aggregated over 4-week)
  - [x] Population normalization (weekly_session_count_norm, total_playtime_min_norm) — removes hot-week effects
  - [x] Combine all features → XGBoost format (flat) + LSTM format (sequential)
  - [x] Extract finalized code into src/feature_engineering/*.py modules
- [x] Phase 3: Dataset construction
  - [x] Churn labels (zero sessions in pred window → churn=1)
  - [x] XGBoost flat aggregation (50K × 43 cols)
  - [x] LSTM 3D tensor (50K × 4 × 38)
  - [x] Stratified train/val/test split (70/15/15, seed=42)
  - [x] Phase 3 validation notebook (14 checks across structure / label / feature)
  - [x] Extract notebook to src/dataset/*.py modules (output byte-identical to notebook)
  - [x] Shared `src/paths.py`, CLI flags on the three pipelines, Phase 2 + 3 validation notebooks ported to `src/dataset/validate.py` (M8)
- [x] Phase 4: Model training — closed by the owner at CHECKPOINT 4 (2026-12-26) as **success criterion not met**; merged on 2026-12-27, not tagged (sequencing per IMPLEMENTATION_PLAN.md)
  - [x] Model config, data loaders, shared evaluator (src/models/)
  - [x] XGBoost EDA + training pipeline (notebook, section 1–2)
  - [x] XGBoost v1 baseline trained — test AUC 0.969, PR-AUC 0.709 (models/xgboost_v1_*)
  - [x] Investigate churn-rate gap (M1) — root cause: unguarded session-count noise (`generate_session_logs.py:185`) lets ~25% of about_to_churn users escape the label via ghost sessions; fix folded into M4
  - [x] Tests + CI safety net before data regen (M2)
  - [x] Harden data generation v2 + regen + retrain XGBoost v2 (M4) — churn 13.62% (in band), test AUC 0.9400 (band 0.85–0.93 **missed**; accepted as is by the owner at CHECKPOINT 3, which is a waiver, not a pass)
  - [x] SHAP feature importance on v2 (M5) — `src/evaluation/shap_analysis.py`, notebook section 3; v2's AUC band was missed (waived)
  - [x] LSTM model (M6) — `src/models/lstm_model.py`, `notebooks/phase4_lstm.ipynb`, five fixed seeds; test AUC 0.9522, PR-AUC 0.716 (models/lstm_v1_*), on the v2 data whose AUC band was missed
  - [x] Ensemble (M7) — `src/models/ensemble.py`, `notebooks/phase4_ensemble.ipynb`, `docs/phase4_results.md`. Success criterion **not met**: test precision 0.717 (needs 0.75), recall gain +16.6pp (needs 2pp); built on v2, whose AUC band was missed (waived)
  - [x] CHECKPOINT 4 (2026-12-26) — Phase 4 closes, recorded as criterion not met. Results and verdict unchanged, no re-test. Merged on 2026-12-27 by the owner's decision; the tag `v0.4.0-phase4` is still held back
- [ ] Follow-up approved at CHECKPOINT 4
  - [x] Fix two feature bugs → `data_version=v2.1-feature-fix`: same raw data, users, labels and splits; val scores unchanged (`configs/data_design.md`, "v2.1")
  - [x] Compare the models again on equal terms: the rule fixed in advance recommends the LSTM on both new test populations (`docs/model_comparison.md`), without showing that XGBoost on weekly values is worse; does not change the M7 verdict
- [x] Next data version `v3` (2026-12-29) — `configs/data_design.md`, "v3". `v3` missed its AUC band (XGBoost ROC-AUC 0.9311 and 0.9365 on two new test populations, band 0.85–0.93). The owner waived that on 2026-12-29; a waiver is not a pass. In `data/` since 2026-12-29; the data before it is in `scratch/v2.1/`
  - [x] Known leak and generator bugs fixed, only users who still play are predicted, validator with 32 checks. Churn 13.56% of all users (band 13–18%) and 13.12–13.14% of the predicted ones (band 12–18%): both met
  - [x] Five models compared with 20 seeds on two new populations — `docs/model_comparison_v3.md`. The populations recommend different models (LSTM, XGBoost), so none is picked; LSTM and XGBoost on weekly values not separated. The M7 verdict stays **not met**
  - [x] `data/raw/` and `data/processed/` replaced with `v3` (2026-12-29, approved by the owner)
- [x] README rewritten (2026-12-29, M11 step 5): results first, targets with their misses, limits of the data, a quick start that was run as written
- [x] Phase 5: Experiment tracking (MLflow — pulled forward to before LSTM work, M3)
- [x] M9: full-scale data run (200K users) — `docs/full_scale_run.md`. Spark needs no tuning, all 27 checks pass, churn 13.75%; four times the users (train and val) raise XGBoost's PR-AUC by 0.023, of which the training users alone give 0.016
- [ ] Phase 6: AWS deployment — on hold by the owner (2026-12-26)
- [ ] Phase 7: MLOps — M11 steps 1–3 approved before Phase 6
  - [x] Training smoke test on 2,000 users (`--scale tiny`), started by hand; passed on GitHub on 2026-12-27
  - [x] Feature drift with Evidently — `src/monitoring/`, `docs/phase7_drift.md`
  - [x] Windows as parameters (`src/windows.py`) and retraining simulation — `docs/phase7_retraining.md`
  - [ ] CloudWatch (needs Phase 6), final README overhaul

**Generated data summary (small scale)**:
| Table | Rows, `v2`/`v2.1` | Rows, `v3` (AUC band missed, waived, not passed) | File size, `v3` |
|---|---|---|---|
| game_catalog | 200 | 200 | 0.0 MB |
| users | 50,000 | 50,000 | 0.5 MB |
| session_logs | 3,560,610 | 3,558,601 | 92.4 MB |
| subscription_events | 38,538 | 37,946 | 0.5 MB |
| payments | 239,048 | 237,149 | 2.3 MB |

**Current state and next step**: see `STATUS.md`.

---

## 4. Key Decisions Log

| Date | Decision | Rationale |
|---|---|---|
| 2025-03-12 | 5 tables: users, session_logs, game_catalog, subscription_events, payments | Payments added because payment behavior was an important feature in the original project |
| 2025-03-12 | Added streaming quality fields (bitrate, jitter, packet_loss) to session_logs | GFN is a streaming service; network quality directly impacts user experience and churn |
| 2025-03-12 | Added demographic fields (age_group, gender) to users | Enables demographic-based analysis and feature engineering |
| 2025-03-12 | AWS as target cloud platform | User preference for practicing AWS services |
| 2025-03-12 | Full MLOps target (CI/CD, monitoring, drift detection) | Maximize learning and interview readiness |
| 2025-03-12 | Git Flow simplified branching with conventional commits | Balance between structure and practicality for solo project |
| 2025-03-12 | Two-tier data volume: small (50K users/3M sessions) for dev, full (200K/30M+) for Spark | Fast iteration during development, realistic scale for Spark practice |
| 2025-03-12 | Regions use Taiwan counties instead of global regions | Matches original project context (Taiwan Mobile collaboration) |
| 2025-03-12 | Added dynamic causal relationships in session generation | Poor quality → early exit, bad experience → skip next session; makes data more realistic and gives LSTM meaningful sequential patterns |
| 2025-03-12 | Added hot event weeks mechanism | Simulates new game launches causing activity spikes; adds non-stationarity to time series |
| 2025-03-12 | Added noise injection layer (AFK, latency spikes, late night) | Prevents overly clean synthetic data; real data has unexplainable outliers |
| 2025-03-12 | Python environment managed with uv | User preference |
| 2025-03-13 | Integrated Docker Spark cluster into project repo (.devcontainer + infrastructure/docker) | Self-contained dev environment: clone → open in Dev Container → ready. Spark 3.5.6 + Java 17 + 2 workers. PostgreSQL/pgAdmin included for potential Phase 5-6 use |
| 2025-03-13 | Feature engineering developed in notebook first, then extracted to .py modules | Notebook for interactive exploration and validation; .py modules for reproducible pipeline |
| 2025-03-13 | Feature design decisions: wow_change week1=null, rolling_slope at aggregation layer, frame_drop_rate simplified to AVG(drops), quality_downgrade_count deferred, new_game_trial_rate week1=null, 0-session days included in daily stats, payment features aggregated over 4 weeks only | Balances completeness with implementation complexity; defers uncertain features |
| 2025-03-19 | Shifted observation window to week 5–8, prediction to week 9–10 | Original week 1–4 obs window preceded the churn decay onset (week 8), making churn labels ineffective. New placement captures early decay signals in obs and meaningful churn in prediction window. Week 1–4 retained as historical baseline for trend features. |
| 2025-03-19 | Split PROJECT_PLAN into lean plan + CLAUDE.md + configs/feature_spec.md | Original 596-line plan was too large. Data schemas/generation logic now live in code. Feature spec is a working checklist in configs/. CLAUDE.md provides AI-agent context. |
| 2026-05-20 | Fixed off-by-one in `generate_session_logs.py` decay logic; introduced explicit `calendar_week = week + 1`; created `configs/temporal_conventions.md` as the canonical timeline doc | Loop counter `week` was 0-indexed but the formula was written assuming 1-indexed, so decay-zero landed on calendar week 10 instead of the intended week 9. Result: Phase 3 churn rate was 3.5% instead of the expected ~15%. Fix: branch on `calendar_week`. All docs now consistently use 1-indexed calendar weeks. Requires Phase 1 data regen + Phase 2 rerun. |
| 2026-06-07 | Anchored `.gitignore` `models/` rule to `/models/` | Unanchored rule also matched `src/models/`, silently ignoring Phase 4 source (config, data_loaders, evaluate, xgboost_model). Commit 2b79a29 had landed empty as a result. Source now tracked. |
| 2026-07-05 | Full repo audit → `DEVELOPMENT_PLAN.md` (roadmap) + `IMPLEMENTATION_PLAN.md` (11 milestones, 5 user checkpoints) | Evidence-based planning before continuing Phase 4. Key findings: zero tests despite two past silent-failure bugs; churn rate 12.2% vs designed 15–18%; XGBoost v1 at 0.969 test AUC saturates the old target. |
| 2026-07-05 | Harden synthetic data (v2): randomized decay onset, partial churners, persona overlap, softer quality shift — one regen cycle combined with the churn-gap fix | XGBoost v1 alone hit 0.969 test AUC, leaving no headroom for the LSTM/ensemble story. Target band for retrained baseline: AUC 0.85–0.93, churn rate 13–18%. |
| 2026-07-05 | Replaced "ensemble AUC ≥ 0.89" with pre-registered criterion: recall at precision ≥ 0.75 (val-frozen threshold) must beat XGBoost by ≥ 2pp | Raw AUC no longer discriminates between models on this data; recall-at-precision reflects the retention use case (how many churners caught at acceptable alert quality). Criterion fixed before LSTM training to avoid post-hoc metric shopping. |
| 2026-07-05 | MLflow (Phase 5) pulled forward to before LSTM work; local file store | Metrics were unversioned (`/models/` gitignored). Tracking must exist before the v1→v2 regen comparison and LSTM sweeps. |
| 2026-07-05 | Docs/structure cleanup: README synced to actual state (roadmap ticks, stack status column, real tree), CLAUDE.md status refreshed, pyproject description filled, deleted orphan pre-split intermediates (`lstm_features.npz`, `xgboost_features.parquet`) | README advertised unbuilt components (tests/, workflows, terraform) and unchecked completed phases; orphans were referenced by no code. |
| 2026-07-05 | M1 complete — churn-gap root cause is the unguarded count jitter at `generate_session_logs.py:185` (`max(0, int(rng.normal(weekly_count, 1)))`): fully-decayed weeks have ~15.9% odds of a ghost session, so 24.75% of about_to_churn users escape the churn label. Fix folded into M4, designed jointly with the partial-churner mechanic (CP1 decision). | Fixing the bug alone would raise churn to ~15.9% but make the data easier (escapees are the current hard cases). One regen cycle: bug guard + deliberate hardening land together. Findings independently verified against raw parquet. |
| 2026-07-05 | M2 complete — added pytest suite (24 tests: labels, split, aggregation/reshape, evaluate, data-invariants), a row-count guard in `reshape_lstm`, ruff config + mechanical cleanup, and a GitHub Actions CI workflow (ruff + `pytest -m "not data"` on push/PR to develop/feature/**/chore/**) | Zero tests existed despite two prior silent-failure bugs (0-indexed decay bug, unanchored .gitignore rule). Safety net needed before the M4 regen so the hardening effect is verifiable, not just asserted. |
| 2026-12-24 | M3 complete — MLflow 3.19 tracking via `src/models/tracking.py::log_run` (experiment `gfn-churn`, tag `data_version`), wired into the XGBoost notebook; v1 baseline backfilled as `data_version=v1-easy` | Kept the local file store decided on 2026-07-05. MLflow 3.x puts that store in maintenance mode and blocks it by default, so `log_run` sets `MLFLOW_ALLOW_FILE_STORE=true`; moving to SQLite is an open question for the owner. |
| 2026-12-24 | M8 done before M4 — `src/paths.py`, CLI flags on the three pipeline entry points, and `python -m src.dataset.validate` (26 checks: 16 from the Phase 2 validation notebook, 10 from Phase 3) | M4 regenerates the data and needs the flags and the runnable validation. Refactor verified by comparing old-code and new-code outputs on the same input. `--output-dir` was added to data generation so new data can be built without overwriting `data/raw/`. The orphan intermediates named in the plan were already gone, and no notebook reads them. |
| 2026-12-24 | M4 CHECKPOINT 2 approved — v2 hardening uses the plan's Starting proposal as written plus the M1 bug fix. Acceptance bands pre-registered before generation: churn rate 13–18%, XGBoost v2 test ROC-AUC 0.85–0.93, at most one parameter adjustment (`configs/data_design.md`, "v2 Hardening") | Bands fixed before seeing any v2 number, so the result cannot be tuned to pass. |
| 2026-12-24 | v2 generator implemented: decay onset {6,7,8}, 25% partial churners (floor 0.15–0.30), casual σ 1→2, softer exit weights, count noise skipped on zero weeks. Details the plan left open: the factor jumps to its final level in week 9 for every onset; partial churners get no guaranteed session; decay profiles use their own random stream so hot weeks stay at 8 and 9 | Without the week-9 jump, onset 7–8 users stay active in the prediction window and churn drops to about 7%. A shared random stream would move the hot weeks and mix that effect into the v1→v2 comparison. |
| 2026-12-24 | v2 round 1 missed the churn band (12.88%, band 13–18%; val ROC-AUC 0.968). The one allowed adjustment: casual week-to-week noise σ 1→2, partial churners 25%→30%. Chosen from train/val only | Both stay within the parameters approved at CHECKPOINT 2. Disconnect counts and frame drops are the main giveaway but were not approved, so they are unchanged and left for the owner. |
| 2026-12-25 | v2 round 2 is the final generation: churn 13.62% (in band), XGBoost v2 test ROC-AUC 0.9400 (band 0.85–0.93 missed). Stopped as pre-registered; no further tuning. Round 1 metrics kept as `xgboost_v2_round1` (local file and MLflow) | One adjustment was allowed and it is used. Remaining giveaway is the disconnect count and frame-drop rate of decaying users, outside the approved scope. |
| 2026-12-25 | M4 CHECKPOINT 3 — the owner accepts the v2 data as it is and lets M5–M7 continue. The AUC band is still **missed** (test 0.9400, bootstrap 95% range 0.934–0.946, band 0.85–0.93). No new generation, no feature changes, no retraining to lower the AUC | Owner's decision after seeing the numbers. It is a waiver, not a pass, and every result built on v2 has to say so. |
| 2026-12-25 | M5 complete — SHAP on XGBoost v2 (AUC band missed, waived), computed on val. `disconnect_rate` is the most used feature (19.8% of total mean abs SHAP). Volume and decay features lead as a group (55.1%); disconnects, frame drops and bad exits together are 35.7%. Those four make up 45% of what separates about_to_churn from everyone else in the score, and 68% against casual users | They are the most used signal but not a necessary one: a refit without them still singles out about_to_churn (AUC 0.980, was 0.991) and val churn AUC goes from 0.952 to 0.940. Within about_to_churn the score cannot tell churners apart (AUC 0.509). |
| 2026-12-25 | M6 complete — LSTM trained with the planned hyperparameters, no search, on v2 (AUC band missed, waived). Five seeds (42, 0, 1, 2, 3) instead of three, by the owner's decision, committed before training; seed 42 is the saved `lstm_v1`. Test: ROC-AUC 0.9522 (XGBoost v2 0.9400), PR-AUC 0.716 (0.645), recall at the val threshold for precision ≥ 0.75: 0.768 (0.603) | Test precision at those thresholds is 0.720 and 0.711, so neither model holds 0.75: about_to_churn users churn 76.4% of the time in val but 73.5% in test, and neither model's score tells churners apart within that group. Most of the LSTM's gain comes from seeing each week: XGBoost on the same weekly values matches its val recall (0.766 and 0.765, five-seed means). |
| 2026-12-25 | M7 complete — ensemble `0.1 * XGBoost v2 + 0.9 * LSTM v1`, weight and threshold frozen on val. **Pre-registered criterion not met:** test precision 0.717 (needs 0.75; bootstrap 95% range 0.691–0.744), recall 0.769 against 0.603 for XGBoost v2 (+16.6pp, range 14.3–19.1, needs 2pp). Both parts are required on test; that reading was committed before the ensemble was scored. Built on v2, whose AUC band was missed (waived). CHECKPOINT 4 is the owner's | The precision is limited by the churn rate within about_to_churn (73.5% in test). The recall gain is the LSTM's: the ensemble adds +0.1pp to it (range −0.2 to +0.4). A 2pp margin is smaller than seed luck: on val, 4 of 4 other XGBoost seeds beat v2 by at least 2pp. Five-seed val means: XGBoost 0.675, LSTM 0.765, ensemble 0.782. |
| 2026-12-25 | M5–M7 re-checked by a second session, no code changed. All tables reproduce from the saved prediction files with separate code; the five LSTMs retrain bit for bit; weights, thresholds and the LSTM scaler use train/val only; the seeds were committed before the first LSTM run. The M7 outcome stands (no weight and no LSTM seed holds 0.75 on test). Qualifiers added to `docs/phase4_results.md`, "Independent check" | The recall measure sits on an edge: resampling val users moves XGBoost v2's val recall between 0.00 and 0.77 (std 0.17, seeds 0.04), so +16.6pp is the gap between two frozen thresholds, not a stable estimate. About half of the precision miss is the draw of the test split (group churn 73.5%, all users 75.0%). A weak signal exists inside about_to_churn (low-activity members churn 87% against 73%) that no saved model uses. v2's AUC band is still missed (waived). |
| 2026-12-26 | CHECKPOINT 4 — the owner closes Phase 4 and records it as **criterion not met**. Results and verdict stay as they are, no re-test, no merge and no tag for now. Approved next, in order: fix two feature bugs (session time after the prediction cutoff; longest inactive streak of users without sessions in weeks 5–8) as `data_version=v2.1-feature-fix` on the same raw data, a new fair model comparison, M9, M11 steps 1–3. M10 and all AWS work are on hold | Owner's decision. The M7 re-check had recommended closing: another round against the same criterion would mostly measure which users were drawn (see "Independent check" in `docs/phase4_results.md`). M11 steps 1–3 need no deployed model, so they can come before M10. |
| 2026-12-26 | Two feature bugs fixed, `data_version=v2.1-feature-fix` on the unchanged v2 raw data. (1) Session time stops at the prediction cutoff: 19,267 sessions of 13,855 users ran past 2024-02-26 00:00. (2) The 307 users without sessions in weeks 5–8 count as inactive: `longest_inactive_days` 28 instead of 0, `vs_baseline` 0 instead of null. Labels and splits are identical. New validation check, 27 in total. `data/processed/` now holds v2.1; the saved Phase 4 models belong to v2 | Val only, five seeds: XGBoost PR-AUC 0.7077 → 0.7093, difference within noise (95% range −0.0035 to +0.0066). Test was not scored. v2's AUC band is still missed (waived), and v2.1 inherits that. Sessions keep their full length across other week boundaries, because that is not future information. Exit type, disconnects and frame drops of a session still running at the cutoff cannot be split and still include what happened after it. |
| 2026-12-26 | New model comparison on two fresh test populations (generator seeds 1001 and 1002, 50,000 users each), rules committed before training. Five models, five seeds each, trained on v2.1. PR-AUC 1001 / 1002: logistic regression 0.694 / 0.695, XGBoost 0.685 / 0.669, XGBoost on weekly values 0.731 / 0.719, LSTM 0.742 / 0.733, ensemble 0.742 / 0.732. **The rule recommends the LSTM on both.** v2.1 still carries v2's missed AUC band (waived, not passed) | To decide which model to deploy later, not to re-test Phase 4. The current XGBoost is the weakest, so M10 should not deploy it as planned; the M10 text is unchanged and waits for the owner. No model tells who inside `about_to_churn` really leaves. Details: `docs/model_comparison.md` |
| 2026-12-27 | M9 done — 200K users (14.3M sessions, not the 30M+ estimated in 2025), seed 42, in separate folders. The session generator now builds its table in chunks, because it needed about 20 GB; the output is unchanged. Spark runs with the default 4 GB driver: 244 s against 122 s for 50K users. 27 of 27 checks pass, churn 13.75%. XGBoost on all users against four separate quarters, rules committed before the data existed: PR-AUC 0.733 against 0.709, 95% range of the difference +0.014 to +0.035 | Validates the pipeline at scale while everything is local and free. Logged as `data_version=v2.1-full`. Same generator as v2, so the missed AUC band (waived, not passed) applies here too; test ROC-AUC is 0.956. The Phase 4 criterion stays not met. |
| 2026-12-27 | M11 steps 1–3 done. (1) `--scale tiny` and a smoke-test workflow, by hand only. (2) Evidently drift report: weeks 11–12 against weeks 7–8, because the plan's weeks 5–8 are twice as long. 31 of 50 columns differ, all explained by users who left, the event weeks and the calendar; no false alarm in 10 unchanged comparisons, latency +10% found, +5% not. (3) Windows are parameters in `src/windows.py`; the defaults reproduce every feature, label and split. Retraining simulation, rules committed first: the model trained on weeks 7–10 has test PR-AUC 0.856 against 0.615 for the old one, and 0.206 against 0.128 among users still playing, so the rule says replace. **It should not be used:** at its threshold it finds 0 of the 331 churners still playing | 72% of the churners in the new window had already stopped (7% in the old one), because the generator lets all full churners stop in week 9. The new model learned to recognize those. The rule had no check of who gets flagged; it was not changed after the result. Independent check (same day): the numbers reproduce and the features use nothing after week 10, but "finds 0" comes from the threshold chosen on all users; with the same number of flags the new model finds more of the churners still playing than the old one (113–127 against 67–89 at 536 flags) and about as many as a rule without a model. v2's AUC band is still missed (waived), and the Phase 4 criterion stays not met. |
| 2026-12-27 | Independent checks of the model comparison and of M9 written into `docs/model_comparison.md` and `docs/full_scale_run.md`. No rule, result or verdict changed. Comparison: the LSTM has the highest mean, but it was not separated from XGBoost on weekly values. M9: +0.024 is the gain from more train and more val users together; the training users alone give +0.016, and +0.008 to +0.010 on val without early stopping | The documents said more than the numbers show. One statement was wrong: the heaviest Spark stage has four large tasks that run at the same time, not five. v2's AUC band is still missed (waived), and the Phase 4 criterion stays not met. |
| 2026-12-27 | Second review of everything since `develop`, by another model (Codex). All tables reproduce and no verdict changes. Fixed now, without effect on any saved dataset, model or result: the validator counts the labels again from the raw sessions and the pipeline refuses raw data with missing days (29 checks); the retraining comparison checks the files it scores and that the window really is two weeks later; the LSTM input has a fixed list of columns and no user can get a week of another one; a gain of exactly 2 points counts; the comparison can be repeated with `--output-dir`. Corrected in the documents: +0.024 is +0.023 (M9), and "uses nothing after the cutoff" was wrong. **Left for the next data version:** the quality columns of sessions running across the cutoff (a leak), the order of generated sessions, upgrades after their downgrade, and the third payment nobody skips | The leak is small on val (LSTM PR-AUC 0.736 → 0.729, same order of the models), and fixing it means new features and training everything again. Predicting only users who still play would need the same, so both can be done at once. The rows above keep their original wording |
| 2026-12-27 | Everything since M2 merged to `develop`: PR #3 to #14, in order, each after its own tests. This includes Phase 4, whose merge had been held back since CHECKPOINT 4. No tag. First run of the training smoke test on GitHub: 2,000 users, Spark included, 29 of 29 checks, test ROC-AUC 0.938 and PR-AUC 0.720, both above the floors | Owner's decision. Merging does not change a result: the Phase 4 criterion stays **not met**, and v2's AUC band stays missed (waived, not passed). |
| 2026-12-28 | Agent workflow set up: `AGENTS.md` (rules for every agent, Codex did not get `CLAUDE.md` before), `STATUS.md` (one page: now, next, open decisions), `agents/` (coordinator, implementer, reviewer), `tasks/_template/`, `.worktreeinclude` and `orca.yaml` for Orca worktrees. `DELEGATION_GUIDE.md` removed | One agent writes, several check: the leak in the quality columns was found by another model after a check by the same one had missed it. Rules, results and open decisions are kept; only their place changed |
| 2026-12-28 | Next data version `v3` before M10. The owner approved its spec and acceptance criteria before the build: fix the leak in the quality columns, the session order, overlapping sessions, the third payment, impossible subscription events and refunds without a date; predict only users with a session in weeks 7–8; the AUC band of v2 (0.85–0.93) without tuning the difficulty; the same five models and rule, 20 seeds, two new populations | Every fix means new features, training everything again and new test users, so all are made at once. What each one changes is therefore unknown, and results are not comparable with `v2.1` |
| 2026-12-28 | Cutoff rule: a session that ends exactly at the cutoff does not count as ended. The spec, criterion C4 and its test were changed by the owner before the real build and before any training on it | A session that starts at the cutoff may have ended the one before it, so its end is not known at the cutoff |
| 2026-12-28 | Scoring gap accepted: after the first prediction of `score`, a damaged population file cannot be repaired, and the run cannot be finished. `src.dataset.validate` has to pass on both populations directly before `score` | The gap stops the run and gives no wrong result, and the validator finds an incomplete table. Both fix rounds of the comparison code were used up |
| 2026-12-29 | `v3` built and scored once. Churn 13.56% of all users, 13.12–13.14% of the predicted ones: both bands met. **R2 missed:** ROC-AUC of XGBoost 0.9311 and 0.9365 on populations 7778 and 8773, band 0.85–0.93 in both. The rule recommends the LSTM on 7778 and XGBoost on 8773, so none is picked. LSTM minus XGBoost on weekly values in PR-AUC: +0.0022 (−0.0089 to +0.0135) and +0.0011 (−0.0095 to +0.0120), not separated. Another model recomputed the results from the saved scores and they agree | The test seeds came from a rule applied to the hash of the frozen models, so nobody chose them. Why R2 was missed was not examined. Details and limits: `docs/model_comparison_v3.md`. The Phase 4 criterion stays not met |
| 2026-12-29 | **The owner uses `v3` as the project's data version with the missed AUC band recorded and waived.** Every document that names `v3` as the current version says so | Owner's decision after seeing the numbers. A waiver is not a pass. Phase 4, the drift report, the retraining simulation and the 200K run belong to `v2`/`v2.1` and are not repeated |

---

*Last updated: 2026-12-29*