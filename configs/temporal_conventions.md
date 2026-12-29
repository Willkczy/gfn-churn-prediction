# Temporal Conventions

> **Single source of truth for week numbering, window boundaries, and the
> churn-decay timeline across this repo.** Any other doc/notebook/code that
> mentions a "week" should be consistent with what is written here.

---

## 1. Week numbering — always 1-indexed calendar weeks

The data spans **12 calendar weeks**: 2024-01-01 to 2024-03-25 (84 days).

| Calendar week | Date range (inclusive start, exclusive end) |
|---|---|
| 1  | 2024-01-01 → 2024-01-08 |
| 2  | 2024-01-08 → 2024-01-15 |
| 3  | 2024-01-15 → 2024-01-22 |
| 4  | 2024-01-22 → 2024-01-29 |
| 5  | 2024-01-29 → 2024-02-05 |
| 6  | 2024-02-05 → 2024-02-12 |
| 7  | 2024-02-12 → 2024-02-19 |
| 8  | 2024-02-19 → 2024-02-26 |
| 9  | 2024-02-26 → 2024-03-04 |
| 10 | 2024-03-04 → 2024-03-11 |
| 11 | 2024-03-11 → 2024-03-18 |
| 12 | 2024-03-18 → 2024-03-25 |

**Rule:** in docs, notebooks, validation reports, and external communication,
always say "week N" using this 1-indexed scheme.

**Internal exception:** Python `for week in range(OBS_WEEKS)` loops produce a
0-indexed counter. In the codebase we always convert immediately:

```python
for week in range(OBS_WEEKS):
    calendar_week = week + 1   # ALWAYS branch on calendar_week
```

Never write `if week >= N` against the raw 0-indexed counter — this is the
source of the historical off-by-one decay bug (see §5).

---

## 2. Window roles

| Window | Calendar weeks | Purpose |
|---|---|---|
| Baseline   | 1–4  | Historical reference for trend features (`*_vs_baseline`, `*_wow_change` from week 1 perspective). Sessions here look "normal" for every persona. |
| Observation | 5–8 | Features are computed here. About-to-churn users start to decay in week 6, 7 or 8 (see §3). |
| Prediction | 9–10 | Churn label window. `churn = 1` iff a user has zero sessions in weeks 9–10. About-to-churn users reach their final decay level in week 9: 0.0, or 0.15–0.30 for partial churners. |
| Buffer     | 11–12 | Reserved for Phase 7: drift monitoring, and labels of the retraining simulation. Not used by the standard dataset. |

These are the default windows. Since M11 (2026-12-27) they are a parameter, `Windows` in
[src/windows.py](../src/windows.py): the baseline is always the weeks right before the observation
window, the prediction window the weeks right after it. The defaults give exactly the same features,
labels and splits as before (`tests/test_windows.py`, `tests/test_feature_windows.py`).

| Use | Options | Baseline | Observation | Prediction |
|---|---|---|---|---|
| Standard dataset | none | 1–4 | 5–8 | 9–10 |
| Retraining simulation | `--obs-start-week 7` | 3–6 | 7–10 | 11–12 |
| Drift, the buffer | `--obs-start-week 11 --obs-weeks 2` | 7–10 | 11–12 | after the data, no labels |

- Both the feature pipeline and the dataset pipeline take these options and need the same ones. The dataset
  pipeline stops if the features were built with another observation window. It cannot see with which baseline
  they were built: a different `--baseline-weeks` goes unnoticed.
- The predicted users follow the window: a session in its last 14 days. Two windows have different predicted users, so
  `--split-from` stops on `v3` data and the retraining simulation cannot be repeated there without a new decision.
- Labels are refused when the prediction window runs past week 12; everybody would count as churned.
- The `*_last_4w` columns cover the whole observation window, so with `--obs-weeks 2` they cover two weeks.
  Features of windows with different lengths cannot be compared.
- `src/dataset/validate.py` only knows 4-week observation windows. Give it the same `--obs-start-week`: it counts the
  labels again from the raw sessions.
- The dataset pipeline also stops if a day of the prediction window has no session at all, because the raw data is then
  incomplete. It does not notice data missing for a part of a day.

### Prediction cutoff: 2024-02-26 00:00

Features may only use what is known at the end of week 8.

- A session belongs to the week (and day) it **starts** in, with its full length. This holds for every
  boundary in the table in §1, including baseline → observation: a session from Sunday 23:00 to Monday
  01:00 counts 120 minutes in the earlier week and nothing in the later one.
- **The cutoff is the exception.** A session still running at 2024-02-26 00:00 counts as a session of
  week 8, but only its minutes before the cutoff count. `build_obs_sessions` caps `end_time` there, so
  every duration and every gap between sessions follows. Until `data_version=v2.1-feature-fix`
  (2026-12-26) the full length was used, which leaked up to 12 hours of the prediction window.
- As a result week 8 loses those minutes while weeks 5–7 keep theirs, so week 8 playtime is slightly
  low compared with the other weeks.
- **Values known only at the end of a session** (exit type, disconnects, frame drops, average latency, …)
  are single values for the whole session and cannot be split at the cutoff. Since `v3` the eight quality columns use
  only sessions with `end_time` < cutoff. A session that ends exactly at the cutoff does not count, because a session that
  starts at the cutoff may have ended it. If no session of a week ended before the cutoff, the columns are null. All other
  features keep a session that ends at the cutoff. In `v3` this leaves out 13,639 sessions, and 99 user-weeks have sessions but
  none that ended in time. `src.dataset.validate` checks where the columns are null and that the
  values are in a possible range; it does not calculate them again.
- *Up to `v2.1` this was a leak:* a session still running at the cutoff counted with what happened after it, 19,267
  sessions of 13,855 users in the standard window. It is small (see "Second review" in `docs/model_comparison.md`).
- **Refunds count from their own date.** A payment is refunded only if `refund_date` < cutoff (since `v3`). Refunded on
  the cutoff day or later, it is a successful payment for the features. Up to `v2.1` there was no such date and a refund
  counted from the day of the payment.
- Payments and subscription events count by their day: the last one before the cutoff is 2024-02-25.
- The churn label also goes by start time. A session that runs past the cutoff does not make a user
  active in the prediction window.

### Predicted users: the last two weeks before the cutoff

Since `v3` only users with a session that starts in the last 14 days of the observation window are in the train, val and
test files: 2024-02-12 00:00 ≤ `start_time` < 2024-02-26 00:00, weeks 7–8. The label is still made for everybody, and
`weekly_features.parquet` keeps everybody. See `data_design.md`, "Who is predicted".

### Phase 2 internal `week_num`

The feature-engineering output (`weekly_features.parquet`) uses a **window-local**
`week_num ∈ {1, 2, 3, 4}` that maps to the **observation window only**:

| `week_num` | Calendar week |
|---|---|
| 1 | 5 |
| 2 | 6 |
| 3 | 7 |
| 4 | 8 |

With other windows, `week_num` 1 is the first week of that observation window.

This is the index baked into `wow_change` (`week_num=1` ⇒ null, no prior week in obs),
`new_game_trial_rate` (same rule), and the slope/aggregation logic in Phase 3.

---

## 3. Churn decay timeline (about_to_churn persona)

`generate_session_logs.py` applies a per-week decay factor to about_to_churn
users. The implementation branches on **`calendar_week`** (see §1).

Since v2 (2026-12-24) each about_to_churn user draws their own decay profile:

- **Onset week** — 6, 7 or 8, equally likely. v1 used week 6 for everyone.
- **Final level** — 0.0 for 70% of them (full churners). The other 30% are
  **partial churners**, with a floor drawn uniformly from 0.15–0.30.

`decay_factor` by onset:

| Calendar week | Onset 6 | Onset 7 | Onset 8 | Window |
|---|---|---|---|---|
| 1–5  | 1.00 | 1.00 | 1.00 | baseline + first obs week |
| 6    | 0.75 | 1.00 | 1.00 | observation |
| 7    | 0.50 | 0.75 | 1.00 | observation |
| 8    | 0.25 | 0.50 | 0.75 | observation (last week) |
| 9–12 | final level | final level | final level | prediction + buffer |

A partial churner never drops below their floor, so with onset 6 and a floor above
0.25 the week-8 factor is the floor. From week 9 the factor **jumps** to the final
level whatever the onset. Continuing the 0.25 steps would leave late-onset users active
in weeks 9–10, and they would not be labeled as churn.

`duration_multiplier` is 0.70 in the onset week and drops 0.15 per week to a minimum
of 0.30.

Formulas (`_decay_multipliers` in
[generate_session_logs.py](../src/data_generation/generate_session_logs.py)):

```python
decay_factor = max(floor, 1.0 - 0.25 * (calendar_week - onset_week + 1))  # weeks < 9
decay_factor = floor                                                      # weeks >= 9
duration_multiplier = max(0.3, 0.7 - 0.15 * (calendar_week - onset_week))
```

Exit-type distribution also shifts to "degraded" weights (more crash/disconnect/timeout) from the onset week on.

**Count noise is skipped when the weekly count is already 0.** In v1 the noise ran on
those weeks too and gave a fully decayed user a ~15.9% chance per week of a "ghost"
session. About 25% of about_to_churn users escaped the churn label that way (M1).

**Expected churn rate:** full churners always yield `churn = 1`, about 15% × 70% = 10.4%
of all users. The rest comes from casual users with naturally quiet fortnights and from
partial churners whose sparse sessions happen to miss weeks 9–10. The first v2
generation gave 12.9%; after the one allowed adjustment it is 13.6% (see
`data_design.md`, "v2 Hardening"). These are v2 rates of all users. v3 keeps the timeline, but has other
sessions and leaves inactive users out of the splits: 13.56% of all users churn, and 13.12–13.14% of the predicted
users in each split. v3 missed its AUC band (XGBoost ROC-AUC 0.9311 and 0.9365 on two new test populations, band 0.85–0.93). The owner waived that on 2026-12-29; a waiver is not a pass.

---

## 4. Where these constants live in code

| Constant | File | Purpose |
|---|---|---|
| `OBS_START = 2024-01-01`, `OBS_WEEKS = 12` | [src/data_generation/generate_session_logs.py:7-8](../src/data_generation/generate_session_logs.py) | Full data window for generation |
| `DECAY_ONSET_WEEKS = (6, 7, 8)`, `DECAY_END_WEEK = 9` | [src/data_generation/generate_session_logs.py](../src/data_generation/generate_session_logs.py) | Churn decay timeline (§3) |
| `DATA_START = 2024-01-01` | notebooks `phase2_feature_engineering.ipynb`, `phase2_feature_engineering_pandas.ipynb` | Week-1 anchor for baseline features |
| `BASELINE_END = OBS_START = 2024-01-29` | same notebooks | Split between baseline (wk 1–4) and obs (wk 5–8) |
| `OBS_END = 2024-02-26` | same notebooks | End of obs window (= start of pred window) |
| `PRED_START = 2024-02-26`, `PRED_END = 2024-03-11` | `notebooks/phase3_dataset_construction.ipynb` | Churn label window (weeks 9–10) |
| `ACTIVE_DAYS = 14` | [src/dataset/config.py](../src/dataset/config.py) | Predicted users: a session in this many days before the cutoff |
| `DATA_START`, `DATA_WEEKS`, `Windows` (all window boundaries) | [src/windows.py](../src/windows.py) | Feature and dataset pipelines; the notebooks keep their own copies |

If you change any of these, update **both** the constant and this doc.

---

## 5. History — the 0-indexed decay bug (2026-05)

**Symptom:** Phase 3 churn rate came out at 3.5% instead of the expected ~15%.

**Root cause:** Pre-fix code at [generate_session_logs.py:154-156](../src/data_generation/generate_session_logs.py) used the 0-indexed loop counter directly:

```python
for week in range(OBS_WEEKS):              # week is 0..11
    if persona == "about_to_churn" and week >= 6:
        decay_factor = 1.0 - 0.25 * (week - 5)
```

Mental model assumed `week` was the 1-indexed calendar week, so decay was
intended to hit zero at week 9 (start of pred window). In reality the 0-indexed
`week=8` (= calendar week 9) gave `decay_factor = 0.25`, not 0.0. Decay-zero
actually landed on calendar week 10. About_to_churn users still produced ~1.5
sessions/user during week 9, so most of them did not get labeled as churn.

**Fix:** Introduce an explicit `calendar_week = week + 1` and branch on that
instead. Decay now hits zero at calendar week 9 as originally intended.

**Lesson — applies to any future timeline change:**
1. Loop counters from `range()` are 0-indexed. Convert at the top of the loop.
2. Branch and compute timeline-dependent quantities on `calendar_week`.
3. If you change boundary weeks, update this doc + `data_design.md` + verify
   the per-persona weekly activity by re-running Phase 3 and checking that
   churn rate is in the expected band.
