# Drift Monitoring (M11, step 2)

Written 2026-12-27. Drift means that the data a model gets today no longer looks like the data it was trained on.
`src/monitoring/drift_report.py` compares the 42 XGBoost features of two windows with Evidently, plus 8 columns for
missing values, and writes an HTML report.

## Outcome

- **Weeks 11–12 can be compared, but not with the observation window as the plan says.** Weeks 5–8 are four weeks,
  weeks 11–12 are two. The comparison here uses weeks 7–8.
- **31 of 50 columns differ between weeks 7–8 and weeks 11–12. None of it is a change in how people play.** It comes from
  users who left, from a game event in week 8, and from the calendar.
- **The report works:** no false alarm in 10 comparisons of unchanged data; a latency increase of 10% or more is
  found, and only in the latency column.
- **It misses small changes:** latency up by 5%, or streaming data lost for 10% of the users.

The data is synthetic. The generator has no lasting change in behavior after week 9, so there was nothing real to
find. v2 missed its AUC band (test 0.9400, band 0.85–0.93); the owner waived that, it did not pass.

## Is there comparable data in weeks 11–12?

| | |
|---|---|
| Sessions | Yes, 497,130, from the same generator as every other week |
| Labels | **No.** They would need weeks 13–14, and the data ends at week 12. Drift in the inputs can be measured, a drop in accuracy cannot |
| Subscription payments | **None**, they are dated the 2nd–6th of each month. Weeks 7–8 have none either |
| Cancellations | Only from week 9 on, by design of the generator |

A two-week window has its own baseline, the four weeks before it: weeks 3–6 for weeks 7–8, weeks 7–10 for weeks
11–12. Counts, sums and longest streaks depend on the length of the window, so the script refuses two windows of
different length.

## Where the differences come from

The same comparison, each time without one more possible reason:

| Compared with weeks 11–12 | Columns that differ | What this step takes out |
|---|---|---|
| Weeks 5–8, all users (the plan) | 37 of 50 | |
| Weeks 7–8, all users | 31 | the different length, and payment days in only one window |
| Weeks 7–8, without `about_to_churn` | 21 | users who leave or play less |
| Weeks 6–7, without `about_to_churn` | **8** | the game event in week 8 (1.73 times the sessions) |

All 8 that are left have a cause that is not behavior:

| Columns | Score | Cause |
|---|---|---|
| 4 payment features and "no payment" | 0.10–0.50 | Some subscriptions are paid in week 6, none in weeks 11–12 |
| `days_since_signup` | 0.33 | Everybody's account is five weeks older |
| `session_count_vs_baseline_last`, `playtime_vs_baseline_last` | 0.25, 0.14 | The baseline of weeks 11–12 contains the event weeks 8 and 9, so normal activity looks low |

- **Leaving users explain the streaming-quality drift.** `disconnect_rate`, `frame_drop_rate` and `crash_exit_ratio`
  differ only while `about_to_churn` is included. Without knowing the reason, this looks like a network that got better.
- **`persona` was used here only to explain.** Real monitoring does not have it. Leaving out users without any
  session (`--active-only`) is possible in practice, but 20 of 49 columns still differ.
- The counts do not add up to a share per cause, because some columns have several.

## Can the report be trusted?

A column counts as drifted from a score of 0.1, Evidently's default. It was not tuned.

| | Change | Columns reported | Highest score |
|---|---|---|---|
| **Unchanged**, weeks 11–12: two random halves of the users, 10 times | none | **0 of 50, all 10 times** | 0.017–0.043 |
| **Changed**, one half altered | latency +1%, +2%, +5% | 0 | 0.017, 0.034, 0.086 |
| | latency +10% | `avg_latency` only | 0.17 |
| | latency +30% | `avg_latency` only | 0.52 |
| | streaming data lost for 5%, 10% of the users | 0 | 0.040, 0.076 |
| | streaming data lost for 20% | the 2 columns for missing streaming data | 0.14 |
| **Changed in the raw sessions**, latency +30% from week 11 on, features rebuilt with Spark | | the same 31 as before **plus `avg_latency`** | 0.53 for `avg_latency` |

- **Evidently ignores missing values.** It would not notice lost data at all, so the script adds the 0/1 columns for them.
- **At least 1,001 users are needed.** Below that Evidently switches to significance tests, where a *low* score means
  drift. The script refuses instead of reading them backwards.
- The scores of numeric columns with more than 5 values were recomputed with SciPy: identical.

## What this means for real use

1. Compare windows of the same length, at the same point of the monthly payment cycle.
2. A drifted column is a reason to look, not a reason to retrain. Here it would have triggered retraining for 31 columns although
   nothing changed.
3. Drift of 31 columns says nothing about accuracy. `docs/phase7_retraining.md` measures that for the next window.

**Limits:** one population and one period. Each column is checked alone, so a change in how two features relate is
not seen. Nothing runs on a schedule and nothing sends an alert.

## Reproduce

```bash
# In the Spark environment, for each window: 6, 7 and 11 (about 1-2 minutes each)
python -m src.feature_engineering.pipeline --input-dir data/raw --output-path WINDOWS/obs11x2/weekly_features.parquet \
    --obs-start-week 11 --obs-weeks 2        # likewise obs7x2 with 7, obs6x2 with 6

uv run python -m src.monitoring.drift_report --reference WINDOWS/obs7x2/weekly_features.parquet \
    --current WINDOWS/obs11x2/weekly_features.parquet --output models/drift/weeks_7-8_vs_11-12.html
uv run python -m src.monitoring.drift_study --windows-dir WINDOWS     # every number on this page
```

`WINDOWS` is any folder git ignores, e.g. `scratch/m11`. The altered raw data is optional: the study uses `WINDOWS/obs11x2_modified`
if it exists. `drift_report` exits with 1 when something drifted. Reports are written to `models/drift/`, which git ignores.
