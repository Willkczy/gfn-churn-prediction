# Feature Engineering Spec

> Features computed at **weekly granularity** over the 4-week observation window (week 5–8).
> Baseline period: week 1–4. Prediction window: week 9–10 (zero sessions → churn = 1).
> Describes data version `v3`; what was different before is marked. `v3` missed its AUC band (XGBoost ROC-AUC 0.9311 and 0.9365 on two new test populations, band 0.85–0.93). The owner waived that on 2026-12-29; a waiver is not a pass
> (`data_design.md`, "v3").
>
> **Prediction cutoff:** all durations stop at 2024-02-26 00:00. A session still running then counts in
> week 8 with its minutes up to the cutoff only (`temporal_conventions.md` §2). This concerns
> `avg_session_duration_min`, `total_playtime_min`, `session_regularity`, `total_playtime_min_norm`,
> `playtime_wow_change`, `playtime_vs_baseline`, `playtime_slope`, `top_game_concentration`,
> `daily_playtime_std`, `daily_playtime_cv` and `session_duration_std`.
> What is known only when a session ends (section 3, only sessions that ended before the cutoff) and refunds (section 6) have their own cutoff rule.

## 1. Session Patterns
- [x] `weekly_session_count` — sessions per week
- [x] `avg_session_duration_min` — average session length
- [x] `total_playtime_min` — total play time per week
- [x] `session_regularity` — std of inter-session time gaps
- [x] `peak_hour_ratio` — % of sessions during peak hours (7pm-12am)
- [x] `weekend_ratio` — % of sessions on weekends

## 1.5 Population Normalization
- [x] `weekly_session_count_norm` — session count / population median for that week
- [x] `total_playtime_min_norm` — playtime / population median for that week

> Removes hot-week effects (1.3-1.8x global activity spikes). Medians computed from active users only (before zero-fill). The `wow_change` features use the normalized values. The `vs_baseline` features and `playtime_slope` use the raw ones, so a hot week stays in them.

## 2. Engagement Decay
- [x] `session_count_wow_change` — week-over-week session count change rate (week 1 = null)
- [x] `playtime_wow_change` — week-over-week playtime change rate (week 1 = null)
- [x] `playtime_slope` — slope of a straight line (least squares) through the four weekly `total_playtime_min`, in minutes per
  week. One value per user, computed at aggregation and only for XGBoost. No rolling average
- [x] `longest_inactive_days` — max consecutive days with no session (within obs window). The streak keeps
  running across weeks, and each week holds the longest streak that reaches into it. A user without any
  session has 7, 14, 21, 28
- [x] `session_count_vs_baseline` — session count of **that week** / the user's average per week in weeks 1–4 (their total / 4).
  One value per week, not the average of the observation window. Null without sessions in weeks 1–4
- [x] `playtime_vs_baseline` — the same with `total_playtime_min`

**Note**: Week 1–4 is a historical baseline for trend features — detecting decline relative to the user's own prior activity, not just cross-user comparison.

## 3. Streaming Quality
Only sessions with `end_time` < cutoff (since `v3`). Their values cover the whole session, so for one that is still running
at the cutoff they are not known yet. A session that ends exactly at the cutoff does not count, because a session that starts
at the cutoff may have ended it. A week with sessions, none of which ended before the cutoff, is **null** in these eight columns,
like a week without sessions. All other sections keep these sessions, with their minutes before the cutoff.

`src.dataset.validate` checks where these columns are null and that the values are in a possible range (ratios within 0–1, the
others not negative). It does not calculate them again; `tests/test_v3_build.py` does, from the raw sessions.

- [x] `avg_latency` — mean latency across sessions
- [x] `avg_fps` — mean frame rate
- [x] `frame_drop_rate` — AVG(total_frame_drops) per session (simplified)
- [x] `disconnect_rate` — disconnects per session
- [x] `avg_bitrate` — mean bitrate
- [x] `avg_jitter` — mean jitter
- [x] `packet_loss_avg` — mean packet loss rate
- [x] `crash_exit_ratio` — % of sessions ending in crash/disconnect/timeout
- [ ] `quality_downgrade_count` — deferred (needs user-level "usual resolution" definition)

## 4. Game Diversity
- [x] `unique_games_played` — distinct games per week
- [x] `genre_entropy` — Shannon entropy of genre distribution
- [x] `new_game_trial_rate` — share of the **distinct games** of the week that the user did not play in an earlier week of the
  observation window. Not a share of sessions, and games from weeks 1–4 count as new. Null in week 1, in a week without
  sessions, and if the user had no session in the earlier weeks of the window
- [x] `top_game_concentration` — % of playtime on most-played game

## 5. Playtime Volatility
- [x] `daily_playtime_std` — std of daily playtime (0-session days included)
- [x] `daily_playtime_cv` — coefficient of variation
- [x] `session_duration_std` — std of individual session lengths

## 6. Subscription & Payment
Refunds (since `v3`): a payment counts as refunded only if `refund_date` < cutoff. If it is refunded on or after the cutoff, it
is still a successful payment when the prediction is made: it counts in `total_spend_last_4w` and `days_since_last_payment`, and
not in `refund_count`. The columns cover payments *made* in the observation window. Raw payments without the column
`refund_date` (data before `v3`) are refused.

- [x] `current_tier_numeric` — free=0, priority=1, ultimate=2. The tier at the start of the 12 weeks, despite the name
- [x] `days_since_signup` — account age
- [x] `tier_changes_count` — number of subscription events in the observation window, renewals included, although the name says
  changes
- [x] `has_downgraded` — binary: ever downgraded
- [x] `total_spend_last_4w` — total payment amount in observation window
- [x] `payment_count_last_4w` — number of payments
- [x] `failed_payment_count` — number of failed transactions
- [x] `refund_count` — number of refunds
- [x] `days_since_last_payment` — recency of last successful payment
- [x] `payment_frequency_change` — payment count change vs prior period

## 7. Output Formats

`weekly_features.parquet` holds every user. The XGBoost and LSTM files hold only the **predicted users**: at least one session
that starts in the last 14 days before the cutoff (since `v3`, see `data_design.md`, "Who is predicted").

### XGBoost (aggregated)
Single row per user. Aggregation strategy by feature type:
- **Mean** (22 cols): behavioral features averaged across 4 weeks
- **Last-week** (9 cols): recency-sensitive features from week 4 only (wow_change, vs_baseline, longest_inactive, new_game_trial + extra last for session_count, playtime, crash_exit)
- **Static** (10 cols): user-level features (tier, spend, payment counts) — same all 4 weeks
- **Slope** (1 col): `playtime_slope` — linear slope of total_playtime across weeks 1-4

NaN handling: left as-is (XGBoost handles NaN natively for `days_since_last_payment`, `payment_frequency_change`, baseline ratios). The means skip the weeks without a value.

### LSTM (sequential)
`(users, 4, num_features)` 3D tensor — one vector per week, 4 weeks.

NaN fill strategy: `wow_change`/`new_game_trial_rate` → 0, `vs_baseline` → 1.0, `days_since_last_payment` → -1, remaining → 0. So the quality columns of a week without an ended session are 0, which is not
a real value (0 ms latency, 0 fps).

### Output files
Stratified by `churn` label, seed=42, 70/15/15 split. Same `user_id` partition
across both formats (a user in xgboost_train is also in lstm_train).

- `data/processed/xgboost_{train,val,test}.parquet` — flat. Up to `v2.1`: 35K / 7.5K / 7.5K rows, all users. `v3`: 34,009 / 7,287 / 7,290 rows,
  the predicted users
- `data/processed/lstm_{train,val,test}.npz` — arrays: `X`, `y`, `user_ids`, `feature_names`

The churn rate is almost the same in each split (stratified; only rounding to whole users differs). Up to `v2.1` it is ~13.6%, for all users. In `v3` it is
13.12% in train and val and 13.14% in test, for the predicted users.

## Design Decisions
- `wow_change` features: week 1 = null (no prior week to compare)
- `playtime_slope`: computed at the aggregation layer, not per-week
- `frame_drop_rate`: simplified to AVG(drops) since total_frames isn't in the schema
- `quality_downgrade_count`: deferred — requires defining "usual resolution" per user
- `new_game_trial_rate`: week 1 = null (no history to compare against)
- 0-session days included in daily stats (important for churn signal)
- Users without any session in weeks 5–8 are inactive, not unknown (since `v2.1-feature-fix`): their
  `longest_inactive_days` ends at 28 and their `vs_baseline` ratios are 0. Before, they got 0 days and a
  null ratio, which the LSTM fill turned into 1.0 ("same as usual"). The ratios stay null only for users
  without sessions in weeks 1–4
- Payment features aggregated over obs window (4 weeks) only
