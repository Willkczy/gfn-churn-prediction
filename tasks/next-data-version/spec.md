# Next data version (`v3`): spec

*Status: approved by the owner on 2026-12-28 (set before the approval commit, not changed after it)*

## Goal
A new data version, `v3`, without the known leak and without the known generator bugs, that predicts churn only for users
who still play. All five models are trained on it and compared once on two new test populations, with enough seeds to
have a chance of separating the LSTM from XGBoost on weekly values. Results of `v3` are not comparable with `v2`/`v2.1`:
the sessions and the predicted users are different.

## In scope
1. **The leak.** Quality columns of sessions still running at the cutoff (`configs/temporal_conventions.md` §2, "Known
   limit"; `docs/model_comparison.md`, "Second review").
2. **Session order.** "Bad experience → skip the next session" acts on the next session in time
   (`configs/data_design.md`, "Bad experience → skip next session").
3. **Overlapping sessions.** No session of a user starts before the previous one has ended. In v2, 618,749 sessions
   (17.4%) do.
4. **Third payment.** Half of the paying about_to_churn users skip it (`configs/data_design.md`, "Two rules that do not
   work as intended").
5. **Subscription events in a possible order.** No downgrade before its upgrade (same section), and nothing after a cancel
   (in v2: 236 downgrades, 62 upgrades, 267 renewals).
6. **Refund dates.** A refund counts only when it has happened before the cutoff.
7. **Who is predicted.** Only users with at least one session in the last two weeks before the cutoff.
8. **Validator and tests** for all of this, and a way to run the `data` tests on another build.
9. **Model comparison on `v3`:** the five models and the rule of `docs/model_comparison_plan.md`, 20 seeds, two new
   populations.
10. **Documentation** of the new version, its results and its limits.

## Out of scope
- **Making the data harder or easier.** Disconnect and frame-drop rates of decaying users stay as they are, although they
  give the persona away. No parameter in `PERSONA_PROFILES`, `QUALITY_PROFILES`, the exit weights or the decay changes.
- Model settings, features not named here, hyperparameter search, and early stopping of XGBoost.
- Repeating Phase 4, the drift report, the retraining simulation or the 200K run. Their results belong to `v2`/`v2.1`.
- AWS, deployment, tags, `develop` → `main`.
- **Known and left as they are; write them into the docs as limits:**
  - `current_tier_numeric` is the tier at the start of the 12 weeks, not the current one.
  - `tier_changes_count` also counts renewals.
  - Payments use the starting tier and continue after a cancel.
  - The LSTM gets 0 for the quality columns of a week without a value (0 ms latency, 0 fps).
  - All about_to_churn users start to leave in weeks 6–8; there is no later wave.

## Decisions already made
| Decision | By | Date |
|---|---|---|
| Next data version before M10 | owner | 2026-12-28 |
| Predict only users with a session starting in weeks 7–8 | owner | 2026-12-28 |
| AUC band as for v2, 0.85–0.93, no tuning of the difficulty | owner | 2026-12-28 |
| Same five models, same rule, 20 seeds, two new populations | owner | 2026-12-28 |
| Also fix events after a cancel, overlapping sessions and refund dates | owner | 2026-12-28 |
| A session counts as ended only if it ended before the cutoff, not exactly at it | owner | 2026-12-28 |
| `src/models/retraining.py` gets its own label `v2.1-feature-fix`, nothing else in that file changes | owner | 2026-12-28 |

## Details that change the result

### Sessions (`generate_session_logs.py`)
For each user and week, in this order:
1. Draw the number of sessions exactly as now (decay, hot week, count noise).
2. Draw the start time of each one as now: weekend or not, day, peak or not, hour, minute. The "late night" noise (1%, same
   day, 0:00–4:59) is part of this step, no longer applied at the end.
3. Start times of one user are at least **5 minutes** apart, also from the last one of the week before. A start that is
   closer is drawn again. It is never moved to another week and never dropped. In v2 this concerns 31,824 starts (0.9%).
4. Sort by start time. Go through them in that order and apply the skip rule: after a bad experience the next session is
   skipped with 35%. As now, a skip uses up the bad experience, and the state carries over into the next week.
5. For a session that is not skipped, draw duration, game, quality, disconnects, exit type and then the AFK and latency
   noise as now. As now, noise does not count as a bad experience: whether a session was bad is decided before it.
6. If a session, AFK included, would still run when the next **kept** session starts, it ends at that start. Its
   `total_frame_drops` is reduced in proportion to the shorter duration (rounded down). All its other columns stay as drawn.

Consequences: starts, weekly counts and churn labels do not depend on step 6. AFK sessions can now be shorter than 3 hours.
`session_id` keeps following the order of generation, so for each user it is also the order in time.

With seed 42 the hot weeks (8 and 9) and the decay profiles stay as in v2; all sessions change.

### Subscription events (`generate_subscription_events.py`)
- Upgrade, then downgrade, then cancel, as now. A downgrade is drawn from the days that are both in the second half of the
  window, as now, and **later than** the user's upgrade. If there is no such day, there is no downgrade.
- The cancel is dated as now. All events of that user **on or after** the day of the cancel are removed. The cancel's
  `from_tier` is the tier on that day, after removal.
- A renewal has the tier of the user at that time in both tier columns. On the day of an upgrade or downgrade the
  renewal comes first.
- So for every user, in the order (`event_date`, `event_id`): `from_tier` of the first event is the tier in `users`, every
  other `from_tier` is the `to_tier` of the event before it, and a cancel is the last event.

### Payments (`generate_payments.py`)
- A paying about_to_churn user has no third monthly payment with a probability of 50%. The random numbers are drawn in the
  same order as now, so for a given seed all other rows are the same as in v2 except `payment_id`.
- New column `refund_date` (same type as `payment_date`): `payment_date` plus 1 to 14 days, all equally likely, for
  `status = refunded`; null for all others. It has its own random stream. It may be later than the end of the data.

### Features (`src/feature_engineering/`)
- **Quality columns:** `avg_latency`, `avg_fps`, `frame_drop_rate`, `disconnect_rate`, `avg_bitrate`, `avg_jitter`,
  `packet_loss_avg`, `crash_exit_ratio` use only sessions with `end_time` < cutoff (the end of the observation window,
  2024-02-26 00:00 by default). A session that ends exactly at the cutoff does not count, because a session that starts at the
  cutoff may have ended it (changed by the owner on 2026-12-28, before it was ≤). All other features keep using the running
  sessions with their minutes before the cutoff.
- A user-week with sessions but no ended one has **null** in these eight columns, like a week without sessions. The
  existing handling of nulls in the XGBoost and LSTM formats stays.
- **Refunds:** for the features, a payment is refunded only if `refund_date` < cutoff. A payment refunded on or after the cutoff
  is treated as a successful one: it counts in `total_spend_last_4w` and `days_since_last_payment`, and not in
  `refund_count`. As now, the columns cover payments *made* in the observation window.
- Raw payments without `refund_date` are refused with a clear message. No silent fallback.
- `weekly_features.parquet` keeps all users, and the population medians are still taken over all active users.

### Dataset (`src/dataset/`)
- Predicted users: at least one session with `start_time` in the last 14 days of the observation window, by default
  2024-02-12 00:00 ≤ start < 2024-02-26 00:00. Applied after the labels and before formatting and splitting. Print how many
  users and churners drop out.
- Label, split shares (70/15/15), stratification and split seed 42 stay. The split is drawn among the predicted users.
- `--split-from` with a dataset that has other users still stops, with a clear message. So the retraining simulation cannot
  be repeated on `v3` without a new decision. That is accepted.

### Validator (`src/dataset/validate.py`)
- Adapted: quality columns are null exactly in the weeks without an ended session, counted from the raw sessions; the splits
  hold exactly the predicted users, counted from the raw sessions.
- New: no overlapping sessions; order of the subscription events as above; `refund_date` as above.
- No existing check is removed or made weaker.

### Paths and version
- `DATA_VERSION = "v3"`.
- Environment variable `GFN_DATA_DIR`, read in `src/paths.py`: a folder with `raw/` and `processed/` that replaces `data/`.
  Without it nothing changes. With it, the `data` tests check that build.
- Until the owner accepts `v3`, `data/processed/` holds v2.1, so the `data` tests **must fail there** in the checks that
  describe the new rules. That is correct and is reported, not repaired.
- The new build goes to `scratch/v3/` (git ignores `scratch/`, but not new folders under `data/`).

### Seeds
| Use | Seed |
|---|---|
| Trial builds while the code is written and reviewed | generator seed **7**. It must not be used for testing models later |
| The `v3` dataset | generator seed 42, not built before step 6 |
| Model seeds | 42 and 0 to 18 (20 seeds) |
| Two test populations | picked by the owner after the freeze. Not 7, 42, 1001 or 1002 |

### Comparison (`src/models/comparison*.py`, `src/evaluation/comparison_report.py`)
- `docs/model_comparison_plan.md` applies: models, settings, measures, ranges (10,000 resamples), margin 0.01 and the rule.
  Different here: the data, 20 seeds, the populations, and only the predicted users of each population are scored.
- Trained on the train split of `v3`; its val split is used for early stopping, ensemble weights and calibration only. **The test split of
  `v3` is not scored.**
- Added as a reference, without effect on the rule: a score without a model, "fewest sessions in weeks 7–8".
- New files `models/comparison_v3_*` and `docs/model_comparison_v3_frozen.json`. The v2.1 comparison (its files, its seeds,
  its prefix, `docs/model_comparison_frozen.json`) stays as it is, and `retraining.py` still finds the v2.1 models.
- `train` and `score` still refuse to run twice. The populations are given on the command line at scoring, not in the code.
  **No test may start a real training run** (`tests/test_comparison.py:136` calls the real `train` and relies on the refusal).

### Environment
All builds, training and scoring on the owner's Mac: Spark 3.5.6 with Java 11 from Homebrew (`AGENTS.md` names Java 17 for
builds outside the container; it is not installed here), `OMP_NUM_THREADS=1`, one heavy job at a time.

## Files
| Area | May change | Must not change |
|---|---|---|
| Acceptance tests (step 2) | new files `tests/test_v3_*.py` | everything else |
| Data, features, dataset (step 3) | `src/data_generation/`, `src/feature_engineering/`, `src/dataset/` **including `validate.py`**, `src/paths.py`, `src/models/config.py` (only `DATA_VERSION` and its comment), `configs/*.md` | `src/models/evaluate.py`, `tests/test_v3_*.py`, `docs/`, notebooks |
| Existing tests (step 3) | `tests/golden/`, `test_feature_engineering.py`, `test_feature_windows.py`, `test_windows.py`, `test_validate.py`, `test_data_invariants.py`, `test_session_decay.py`: only where this spec changes the behavior, each change explained in the report | all other existing tests |
| Comparison code (step 3, second task) | `src/models/comparison.py`, `src/models/comparison_config.py`, `src/evaluation/comparison_report.py`, `tests/test_comparison.py` | `src/models/evaluate.py`, `docs/model_comparison*`, files in `models/` |
| Freeze (step 6) | `docs/model_comparison_v3_frozen.json` | all code |
| Write-up (step 9) | `docs/model_comparison_v3.md`, `configs/*.md`, `AGENTS.md`, `PROJECT_PLAN.md`, `README.md` (only numbers that are now wrong) | results files, code |

## Risks
| What could go wrong unnoticed | What would catch it |
|---|---|
| The leak is closed for one column but not for another, or only for sessions and not for refunds | C3, which changes every value known only after the cutoff |
| The cutoff test proves nothing because its data has no running session or no late refund | C3 requires a minimum number of both |
| A fix changes counts or labels as a side effect | C6 and C9; R1 |
| Users drop out in one format only, or the split still holds inactive users | C5, counted from the raw sessions |
| Golden files are regenerated and hide an unintended change | Reviewers get the difference per column; only columns named in this spec may differ |
| Shorter overlapping sessions change playtime mostly for hardcore users and make churners easier to spot | Not prevented. R2 shows the total effect; the docs name it |
| Somebody looks at the churn rate or scores of the real build early and adjusts the code | Trial builds use seed 7; seed 42 is built only in step 6 |
