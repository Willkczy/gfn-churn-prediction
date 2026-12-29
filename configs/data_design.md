# Data Generation Design

> How the synthetic data was generated and why. Read this before feature engineering or modeling — understanding the embedded patterns is essential for interpreting model behavior.
>
> The sections up to "Noise & Non-Stationarity" describe what the code generates now, data version **`v3`**. What changed
> from v2 to v3, who is predicted, the results and which limits stay is in ["v3"](#v3). v3 missed its AUC band (XGBoost ROC-AUC 0.9311 and 0.9365 on two new test populations, band 0.85–0.93). The owner waived that on 2026-12-29; a waiver is not a pass. The sections "v2 Hardening" and "v2.1" are
> history: their numbers belong to those versions.

## User Personas (4 types)

| Persona | % of Users | Behavior | Churn Risk |
|---|---|---|---|
| **Hardcore** | 20% | High frequency (14/wk), long sessions (150 min), ultimate/priority tier | Low |
| **Regular** | 35% | Moderate frequency (6/wk), 90 min sessions, priority tier | Moderate |
| **Casual** | 30% | Low frequency (2/wk), short sessions (40 min), mostly free tier | Higher |
| **About-to-churn** | 15% | Starts like Regular, then decays: declining frequency, shorter sessions, worse quality | Very High |

**Subscription tier is persona-dependent** (not random):

| Persona | free | priority | ultimate |
|---|---|---|---|
| hardcore | 5% | 35% | 60% |
| regular | 20% | 55% | 25% |
| casual | 70% | 25% | 5% |
| about_to_churn | 50% | 35% | 15% |

> `persona` column exists in users table but must be **excluded from model features** — it's data leakage.

## Churn Decay Mechanism (about_to_churn users)

This is the core pattern the model should learn to detect. Week numbers below
are **1-indexed calendar weeks**. The full decay table is in
[temporal_conventions.md](temporal_conventions.md) §3.

- Each user starts to decay in week 6, 7 or 8 (equally likely). The session factor drops
  0.25 per week from then on.
- **Full churners** (70%): factor 0.00 from week 9 → no sessions → `churn = 1`.
- **Partial churners** (30%): the factor stops at a floor of 0.15–0.30, so they keep sparse
  sessions in weeks 9–10 and most of them are labeled `churn = 0`.
- `duration_multiplier` = max(0.3, 0.7 − 0.15 × (`calendar_week` − onset week))
- Exit type shifts from [85% normal, 5% crash, 7% disconnect, 3% timeout] to **[70% normal, 12% crash, 13% disconnect, 5% timeout]** from the onset week on
- Session count and duration progressively decline

**Implication for modeling**: the observation window (weeks 5–8) shows 1–3 decayed weeks, depending on onset. Users with onset in week 8 are hard to spot. Partial churners look like churners in the features but usually carry a `churn = 0` label, so even a model that recognizes every about_to_churn user cannot reach perfect precision.

## Dynamic Causal Relationships

These create realistic sequential dependencies — important for LSTM:

### Poor quality → early exit
- Latency > 100ms → probability `min(0.6, (latency-100)/200)` to quit early (duration × 20-70%)
- Each disconnect has 30% chance to terminate session (duration × 30-80%)
- Exit type forced to "disconnect" when triggered

### Bad experience → skip next session
- Triggered when exit_type is crash/disconnect or latency > 120ms
- Next session has **35% chance to be skipped entirely**. A skip uses up the bad experience, and the state carries over
  into the next week
- Creates gaps in session sequences
- **"Next" means next in time** (since v3). All start times of a week are drawn and sorted first, then the rule goes through
  them in that order
- AFK sessions and latency spikes are noise and do not count as a bad experience: whether a session was bad is decided
  before them
- *Up to v2.1, "next" meant next in the order of generation.* The day and hour of each session were drawn afterwards, so a
  bad session on Sunday could remove one that would have been on Monday of the same week. In weeks 5–8, 549,927 of 1.28M
  sessions started before the one generated just before them. In that data, do not explain a gap in time as the reaction
  to the session before it.

**Implication for modeling**: Session-level features (latency, exit type) causally affect engagement features (session count, inactive days). LSTM should capture this sequential dependency.

### Sessions of a user follow each other
Since v3 (in v2, 618,749 sessions, 17.4%, started while an earlier one was still running):
- Start times of one user are at least 5 minutes apart, also across weeks. A start that is closer is drawn again.
- A session that would still run when the next one starts ends at that start. Its `total_frame_drops` shrink in proportion
  to the shorter duration (rounded down); all other columns stay as drawn, `exit_type` included.
- `session_id` follows the order of generation, so for one user it is also the order in time.

## Streaming Quality Profiles (per tier)

| Tier | Latency (μ,σ) | FPS (μ,σ) | Bitrate (μ,σ) | Jitter (μ,σ) | Packet loss (μ,σ) |
|---|---|---|---|---|---|
| free | (50, 20) | (45, 10) | (10, 3) | (30, 15) | (0.05, 0.03) |
| priority | (30, 10) | (55, 8) | (25, 5) | (15, 8) | (0.02, 0.01) |
| ultimate | (18, 5) | (58, 5) | (40, 8) | (8, 4) | (0.008, 0.005) |

**Implication for modeling**: Quality features are correlated with tier. The model should learn that quality degradation *within* a tier is a churn signal, not just absolute quality levels.

## Session Behavior Profiles

| Persona | Sessions/week (μ,σ) | Duration min (μ,σ) | Peak hour ratio | Weekend ratio |
|---|---|---|---|---|
| hardcore | (14, 3) | (150, 40) | 0.5 | 0.4 |
| regular | (6, 2) | (90, 30) | 0.6 | 0.5 |
| casual | (2, 2) | (40, 15) | 0.7 | 0.6 |
| about_to_churn | (5, 2) | (80, 25) | 0.6 | 0.5 |

Sessions/week is drawn once per user and clamped to at least 1. Each week then adds noise
(σ = 2 for casual, 1 for everyone else), unless the user has fully decayed that week.

## Subscription & Payment Patterns

**Event probabilities by persona** (in 12-week window):

| Persona | upgrade | downgrade | cancel | renew |
|---|---|---|---|---|
| hardcore | 5% | 2% | 1% | 80% |
| regular | 15% | 10% | 5% | 60% |
| casual | 10% | 15% | 10% | 40% |
| about_to_churn | 3% | 35% | 40% | 15% |

**Order of the events of one user** (since v3), sorted by `event_date` and then `event_id`:
- The first event starts from the tier in `users`, every other one from the tier the event before it led to.
- A downgrade is later than the upgrade. If the upgrade is on the last day, there is no downgrade.
- A cancel is the last event: everything drawn for that day or later is removed.
- A renewal keeps the tier the user has at that time. On the day of an upgrade or downgrade the renewal comes first.

**Payments**: a paying user has a monthly payment in January, February and March. About_to_churn users skip the third one with a
50% chance.

**Refunds**: `refund_date` (new in v3) is the day a refunded payment was paid back, 1 to 14 days after `payment_date`, all
equally likely. It is null for every other payment and can be later than the last day of the data. The column `status` alone
says what became of a payment in the end, not what was known at the cutoff.

**Payment failure/refund rates**: hardcore 2%/1%, regular 3%/2%, casual 5%/3%, about_to_churn **10%/8%**

**Temporal bias**: Downgrades biased toward 2nd half of window. Cancels biased toward last third.

**Rules that did not work as intended in v2 and v2.1** (found 2026-12-27, fixed in v3):
- About_to_churn users were meant to skip the 3rd monthly payment with a 50% chance. The code recorded the payment first and
  then ended a loop that was over anyway, so **nobody skipped it**: all 3,711 paying about_to_churn users have three payments.
- The upgrade was applied before the date of the downgrade was drawn. For 106 of the 459 users with both, the downgrade
  starts from the upgraded plan but is dated *before* the upgrade. 25 users who started on the free tier have
  downgraded before the prediction cutoff because of an upgrade after it.
- Events went on after a cancel: 236 downgrades, 62 upgrades and 267 renewals.
- There was no `refund_date`, so a refund counted from the day of the payment.

**Implication for modeling**: These rates differ between the personas, but little of that can be seen at the default cutoff
(2024-02-26):
- A cancel is dated 2024-02-26 (day 56) at the earliest, so **no feature can see one**.
- A downgrade is dated 2024-02-12 (day 42) at the earliest, so only those of weeks 7 and 8 are seen.
- The third monthly payment is due 2024-03-02 to 03-06, so nobody has skipped it yet.
- Failed payments are seen, and refunds paid back before the cutoff.

On v2 the model hardly used `has_downgraded`, `tier_changes_count` and `failed_payment_count` ("What the v2 model uses" below).

## Noise & Non-Stationarity

### Hot event weeks (2–3 random weeks)
- Activity multiplier: 1.3x–1.8x on session count (all users)
- Simulates new game launches — adds non-stationarity

### Noise injection
- **2% AFK sessions**: duration 3–12 hours, fps 1–10, exit_type = timeout. Since v3 one can be shorter, because it ends when
  the user's next session starts
- **3% latency spikes**: latency 150–400ms, jitter 50–150ms, packet_loss 0.05–0.2
- **1% late night sessions**: start at 0:00–4:59 of the same day instead. Since v3 this is part of drawing the start time

### Other rules
- Free tier: session capped at 60 minutes
- Game selection weighted by popularity (S=10x, A=5x, B=2x, C=1x)
- Peak hours: 19:00–23:59; off-peak: 08:00–18:59
- Resolution distribution varies by tier (free mostly 720p/1080p, ultimate mostly 1440p/4K)

**Implication for modeling**: Noise means the model can't rely on clean thresholds. In a hot week the session count of every user is multiplied by the same factor, but the effect is not equal: counts are rounded, and zero stays zero. Week-over-week changes of the raw values then say less about one user. Two groups of features react differently:
- The `*_norm` and `*_wow_change` features use values divided by the median of the week, which removes most of the effect.
- **The `*_vs_baseline` features and `playtime_slope` use raw values, so a hot week stays in them.** In v3, regular users
  average 1.02 in `session_count_vs_baseline` in weeks 5–7 and 1.84 in week 8, which is hot. A hot week in the baseline works the
  other way: in the population with seed 7778 (weeks 2 and 4 hot) they average 0.76 in weeks 5, 7 and 8.

A comment in `engagement_decay.py` still says that the effect washes out. It does not.

## v2 Hardening

What changed from v1. Round 1 is the proposal approved at CHECKPOINT 2 (2026-12-24);
round 2 is the one allowed adjustment. v3 keeps all of these parameters.

| Parameter | v1 | Round 1 | Round 2 |
|---|---|---|---|
| Decay onset | week 6 for everyone | week 6, 7 or 8 | same |
| Partial churners (final level 0.15–0.30 instead of 0.0) | none | 25% | **30%** |
| Casual sessions/week (μ, σ between users) | (2, 1) | (2, 2) | same |
| Casual count noise σ from week to week | 1 | 1 | **2** |
| Exit weights while decaying (normal/crash/disconnect/timeout) | 50/18/22/10% | 70/12/13/5% | same |
| Count noise on fully decayed weeks | applied (M1 bug) | skipped | same |

The plan left three details open. They were settled before round 1 was generated:

- **Weeks 9+ for late onset:** the factor jumps to its final level in week 9. Only then do
  full churners with onset 7–8 have no sessions in the prediction window.
- **Casual σ:** the plan says "widen" without a number. 2 matches the σ of regular and
  about_to_churn.
- **Partial churners have no guaranteed session.** Their floor goes through the same
  rounding and noise as every other week, so some of them end up with `churn = 1`.

Everything else is as in v1, including the hot event weeks (8 and 9 with seed 42), the
disconnect counts and the frame-drop rates of decaying users.

### Pre-registered acceptance bands

Written and committed on 2026-12-24, **before** any v2 data was generated
(IMPLEMENTATION_PLAN.md M4, CHECKPOINT 2 approved by the owner the same day).

| Measure | Band |
|---|---|
| Overall churn rate (all users) | **13–18%** |
| Retrained XGBoost (`xgboost_v2`, unchanged `XGB_PARAMS`) test ROC-AUC | **0.85–0.93** |

Rules fixed in advance:

- If either measure is outside its band, the generation parameters may be adjusted **once**.
  Both sets of numbers are kept. If the second result is still outside, stop and report.
- The adjustment may only use the parameters approved at CHECKPOINT 2: decay onset, partial
  churners, casual frequency variance, exit-type weights, and the count-noise guard.
- Test data is scored once per generated dataset, at the final evaluation. Thresholds and the
  choice of adjustment look at train/val only.

### Round 1 result and the adjustment

Round 1 missed the churn band: **12.88%** (6,440 of 50,000). Its val ROC-AUC was 0.968,
almost the same as v1 (0.972). The adjustment was chosen from round 1 train/val results only,
and written down before round 1 was scored on test and before round 2 was generated:

- **Casual week-to-week noise σ 1 → 2.** The proposal wants casual users with naturally quiet
  fortnights. The wider σ between users barely did that (casual churn 3.3% → 3.8%), because
  the clamp at 1 session/week cuts off the low end.
- **Partial churners 25% → 30%.** More users who fade like churners but are labeled 0.

Estimate for round 2, from reweighting round 1 val predictions: churn 13.6%, val ROC-AUC
about 0.958. **The AUC band is not expected to be met.** Within the approved parameters, even
extreme values that keep churn at 13% or more were estimated at 0.937 or higher. The reason is
the disconnect count and frame-drop rate of decaying users, which still identify the
about_to_churn persona (val ROC-AUC 0.997 for persona) and are outside the approved scope.

### Final result: churn band met, AUC band missed

| | v1 | Round 1 | Round 2 (current) | Band |
|---|---|---|---|---|
| Churn rate | 12.23% | 12.88% | **13.62%** | 13–18% ✅ |
| Test ROC-AUC | 0.9688 | 0.9712 | **0.9400** | 0.85–0.93 ❌ |
| Test PR-AUC | 0.7090 | 0.7726 | 0.6448 | |
| Val ROC-AUC | 0.9720 | 0.9679 | 0.9517 | |
| Val recall at precision ≥ 0.75 | 0.881 | 0.857 | 0.626 | |
| Val ROC-AUC when the score is used to guess about_to_churn | 0.9994 | 0.9969 | 0.9907 | |

The adjustment is used up, so generation stops here. At CHECKPOINT 3 (2026-12-25) the owner
accepted this version and let M5–M7 continue. That is a waiver: **the AUC band stays missed.**
Churn by persona in round 2: about_to_churn 75.0% (full churners 100%, partial 17.9%),
casual 8.0%, regular 0.2%, hardcore 0%.

What still gives the answer away: decaying users average 1.5 disconnects per session against
0.3 for everyone else, and drop about 5× as many frames. Neither was in the approved scope.
Retraining without the four disconnect, frame-drop and exit-type columns lowers val ROC-AUC
from 0.952 to 0.940.

### v2.1: same data, two feature bugs fixed

`data_version=v2.1-feature-fix` (2026-12-26) uses the v2 raw files unchanged. Users, labels and the
train/val/test split are identical; 12 of the 38 weekly features change.

| Fix | Users | Columns |
|---|---|---|
| Session time stops at 2024-02-26 00:00 | 13,852 of 50,000, week 8 only | playtime, session length, gaps between sessions, volatility, top-game share. Week 8 playtime drops 3.0% in total, by a median of 68 minutes per affected user |
| Users without sessions in weeks 5–8 are inactive | 307, all four weeks | `longest_inactive_days` 0 → 7, 14, 21, 28; `*_vs_baseline` null → 0 for the 291 who played in weeks 1–4 |

The two population-normalized playtime columns also move slightly for almost everyone, because the
week 8 median changes.

XGBoost with unchanged settings, five fixed seeds, **val only**:

| Mean (range) | v2 | v2.1 |
|---|---|---|
| ROC-AUC | 0.9516 (0.9509–0.9521) | 0.9520 (0.9509–0.9542) |
| PR-AUC | 0.7077 (0.7024–0.7117) | 0.7093 (0.7076–0.7110) |
| Recall at precision ≥ 0.75 | 0.675 (0.626–0.717) | 0.689 (0.629–0.748) |

The fixes do not change the scores: resampling the val users gives a PR-AUC difference between −0.0035
and +0.0066 (95% range). So the leaked session time was not what made v2 easy. v2.1 was not scored on
test. It is built on v2, so the **missed AUC band and its waiver apply to v2.1 as well**.

### What the v2 model uses (SHAP, M5)

Measured on val; details in `notebooks/phase4_xgboost.ipynb`, section 3.

- `disconnect_rate` is the most used feature. Together with frame drops and bad exits it makes up
  35.7% of total mean |SHAP|; volume and decay features make up 55.1%.
- Those four columns are 45% of what separates about_to_churn from everyone else in the score,
  and 68% against casual users.
- The signal is redundant. A refit without the four columns still singles out about_to_churn
  (AUC 0.980, was 0.991), and removing `disconnect_rate` alone leaves val churn AUC at 0.951.
- The payment and subscription signals described above barely register: `has_downgraded`,
  `tier_changes_count` and `failed_payment_count` are close to zero, and every cancellation is
  dated after the observation window.

## v3

`data_version=v3`. The owner approved its spec on 2026-12-28 and uses it as the project's data version since 2026-12-29,
**although it missed its AUC band** ("Results" below). The miss is waived; a waiver is not a pass. It removes the known leak and the known generator bugs and predicts
churn only for users who still play. The full rules are in `tasks/next-data-version/spec.md`, the acceptance criteria in
`tasks/next-data-version/acceptance.md`. The build is in `scratch/v3/` on the owner's Mac, not in git.

**Results of v3 are not comparable with v2 or v2.1**: the sessions and the predicted users are different. All fixes are made
at once, so nothing here says what one of them changes on its own.

| Area | v2 / v2.1 | v3 |
|---|---|---|
| Skip after a bad experience | next session generated | next session in time |
| Sessions of one user | 17.4% start while an earlier one still runs | never overlap, starts at least 5 minutes apart |
| Third monthly payment of about_to_churn users | nobody skips it | skipped with a 50% chance |
| Subscription events | impossible orders, events after a cancel | every event is possible after the one before it |
| Refunds | no date | `refund_date`; count only if before the cutoff |
| Quality features | include sessions still running at the cutoff | only sessions that ended before the cutoff, not exactly at it: a session starting then may have ended it |
| Predicted users | everybody | users with a session in the last two weeks before the cutoff |

**What stays the same.** No parameter of the personas, the streaming quality, the exit weights or the decay changes. For the
same seed, `users`, `game_catalog`, the hot weeks (8 and 9 with seed 42) and the decay profiles are those of v2. So are the
payments, apart from the skipped third payments, `payment_id` and the new column. All sessions are different.

### Who is predicted

Only users with at least one session that starts in the last 14 days before the cutoff, by default from 2024-02-12 00:00 to
before 2024-02-26 00:00. Whoever has not played for two weeks has already left when the prediction is made.

- The filter comes after the labels and before the formats and the split. The dataset pipeline prints how many users and churners
  drop out. The label, the shares 70/15/15, the stratification and the split seed 42 stay.
- `weekly_features.parquet` keeps all users, and the population medians are taken over all active users.
- `--split-from` stops when the other dataset has other users. So the retraining simulation (`docs/phase7_retraining.md`)
  cannot be repeated on v3 without a new decision.

### Results

Generator seed 42. The bands were fixed on 2026-12-28, before the build.

| Measure | Result | Band | |
|---|---|---|---|
| Churn, all 50,000 users (R1a) | 13.56% (6,779) | 13–18% | met |
| Churn, predicted users in train / val / test (R1b) | 13.12% / 13.12% / 13.14% | 12–18% | met |
| ROC-AUC of XGBoost, mean of 20 seeds, on populations 7778 / 8773 (R2) | 0.9311 / 0.9365 | 0.85–0.93 in both | **missed, waived** |

No parameter was adjusted and no other seed was tried. Why R2 was missed was not examined. The test split of v3 was never scored.
The model comparison is in `docs/model_comparison_v3.md`.

| Rows | v2 / v2.1 | v3 |
|---|---|---|
| `users` | 50,000 | 50,000 |
| `session_logs` | 3,560,610 | 3,558,601 |
| `subscription_events` | 38,538 | 37,946 |
| `payments` | 239,048 | 237,149 |
| Users in train / val / test | 35K / 7.5K / 7.5K | 34,009 / 7,287 / 7,290 |

- 48,586 users are predicted. 1,414 drop out, 402 of them churners.
- Churn of the predicted users by persona: about_to_churn 74.2%, casual 7.3%, regular 0.1%, hardcore 0%.
- 48.8% of the 3,711 paying about_to_churn users have a third monthly payment. 5,529 payments are refunded.

### What the checks do not cover

- **`src.dataset.validate` does not calculate the eight quality columns again.** It checks where they are null and that the values
  are in a possible range (ratios within 0–1, the others not negative). So it also passes on a build whose values come from the
  wrong sessions. `tests/test_v3_build.py` computes the values again from the raw sessions; run it with
  `GFN_DATA_DIR`.
- **A damaged population cannot be repaired once scoring has started** (gap accepted by the owner, 2026-12-28).
  `src.models.comparison score` writes down the data of both populations before the first prediction and later refuses
  anything else. If a weekly table is incomplete, one population can be scored and the other one never. No wrong
  result comes out of it, the run stops. So run `src.dataset.validate` on every population directly before `score`.

### Known limits, left as they are

- **The persona still shows.** Disconnect and frame-drop rates of decaying users are unchanged and give about_to_churn away,
  as described for v2 above.
- **Shorter sessions are not spread evenly.** Ending a session when the next one starts shortens playtime mostly for users with
  many sessions, which are the hardcore ones. That can make churners easier to spot. It was not prevented.
- `current_tier_numeric` is the tier at the start of the 12 weeks, not the current one.
- `tier_changes_count` also counts renewals.
- Payments use the starting tier and continue after a cancel.
- The LSTM gets 0 for the quality columns of a week without a value (0 ms latency, 0 fps). Since v3 this includes weeks with
  sessions of which none ended before the cutoff.
- All about_to_churn users start to leave in weeks 6–8. There is no later wave.
