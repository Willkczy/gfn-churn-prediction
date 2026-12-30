# AGENTS.md

Rules and facts every agent needs, whatever tool runs it (Claude, Codex, …). Keep it to what is true in every
session. Where the project stands is in `STATUS.md`; why things were decided is in `PROJECT_PLAN.md`.

## Project
GFN Churn Prediction — end-to-end ML pipeline predicting user churn on a cloud gaming platform (modeled after NVIDIA
GeForce NOW). Synthetic data, PySpark feature engineering, XGBoost and LSTM, MLOps. Portfolio project, one owner.

## Hard rules
- `persona` must NEVER be a model feature. It is the generator's label for the user, so it leaks the answer.
- Week arithmetic branches on the 1-indexed `calendar_week`, never on a 0-indexed loop counter
  (`configs/temporal_conventions.md` §1). This bug shipped once.
- Features may use nothing that happened after the prediction cutoff. The known violation, quality columns of sessions still
  running at the cutoff, is in `v2` and `v2.1`; `v3` fixes it.
- Never commit anything under `data/`, `models/` or `mlruns/`, nor credentials, AWS account IDs or `.tfstate` files.
- Never overwrite `data/raw/`, `data/processed/` or `models/`. Write to a new folder with `--output-dir`,
  `--output-path` or `--processed-dir`. The saved Phase 4 models belong to data `v2`, and the Phase 4 notebooks would
  overwrite `models/xgboost_v2*` and `lstm_v1*` when run on newer data.
- Acceptance criteria are fixed before the result is known and never changed afterwards. A miss is recorded as a miss.
- No AWS work and no deployment code until the owner says so.
- Only the owner merges to `develop` or `main`, tags, and answers a CHECKPOINT.
- If code and docs disagree, report it. Do not silently pick one.
- After a change to data generation, features or dataset construction, rerun the affected stages and all tests before
  committing.

## Required reading
Read these before you write code, also when the task does not name them:

| You change | Read first |
|---|---|
| Data generation, features, labels, splits | `configs/temporal_conventions.md`, `configs/data_design.md`, `configs/feature_spec.md` |
| Models, training, evaluation | `configs/data_design.md`, `configs/temporal_conventions.md` §2 |
| Anything that belongs to a milestone M1–M11 | That milestone and "Global rules" in `IMPLEMENTATION_PLAN.md`; follow it |

## Never claim
These are the owner's rulings on how results may be described. They hold in docs, commits, PRs and reports.

| Never write | Because | Source |
|---|---|---|
| The Phase 4 (M7) criterion was passed | Ensemble test precision 0.717, needed 0.75. Closed as **not met** | `docs/phase4_results.md` |
| The v2 data passed its bands | Test AUC 0.9400, band 0.85–0.93. The owner waived it, that is not a pass | `configs/data_design.md`, "v2 Hardening" |
| +16.6pp recall is a stable gain | It is the gap between two thresholds frozen on val and moves a lot with the val sample | `docs/phase4_results.md`, "Independent check" |
| XGBoost on weekly values is worse than the LSTM | Not shown. The LSTM's mean is higher, but the ranges include 0 | `docs/model_comparison.md` |
| +0.023 PR-AUC is the effect of more training users | It includes more val users. Training users alone give +0.016 | `docs/full_scale_run.md` |
| The retrained model's PR-AUC of 0.856, on its own | At its threshold it finds none of the churners who still play; that is about the threshold | `docs/phase7_retraining.md` |
| The features use no future information | In `v2`/`v2.1`, 19,267 sessions still running at the cutoff leak a little. `v3` fixes this known leak; its tests cover the changes named in C3 and C4, not every possible way | `docs/model_comparison.md`, "Second review"; `tasks/next-data-version/acceptance.md` |
| `v3` passed, or nearly passed, its AUC band | XGBoost ROC-AUC 0.9311 and 0.9365 on the two test populations, band 0.85–0.93. The owner waived it, that is not a pass | `docs/model_comparison_v3.md` |
| One of the models is the best on `v3` | The two test populations recommend different models, so none is picked | `docs/model_comparison_v3.md` |
| The LSTM and XGBoost on weekly values are equally good on `v3` | Not separated in PR-AUC is not the same as equal | `docs/model_comparison_v3.md` |
| `v3` or its models are better or worse than `v2.1` | Other predicted users and other sessions, so the numbers cannot be compared | `configs/data_design.md`, "v3" |

**Used-up test users.** Already scored, so never use them to choose or tune anything: the v2 test split (also on weeks
7–10 / 11–12), the populations with generator seeds 1001, 1002, 7778 and 8773, and the test users of the 200K run. The test
split of `v3` was never scored.

**Not for tests either:** generator seed 7. It was used for the trial builds of `v3` and never scored, but models must not be tested
on it later.

## Data version
The project's data version is **`v3`**. It missed its AUC band (0.9311 and 0.9365, band 0.85–0.93); the owner waived that on
2026-12-29, which is not a pass. Every document that names `v3` as the current version says so in the same place.
- On the owner's Mac, `data/raw/` and `data/processed/` hold `v3` since 2026-12-29. It is not in git. `scratch/v3/` is the
  read-only original with checksums.
- The data before it, raw `v2` and processed `v2.1`, is in `scratch/v2.1/`, read only and with checksums. The `data` tests describe `v3`
  and fail on it.
- `GFN_DATA_DIR` is a folder with `raw/` and `processed/` that replaces `data/` everywhere except in the Spark pipeline. **Also as
  the default output:** with it set, data generation and the dataset pipeline overwrite that build unless told otherwise.
- Phase 4, the drift report, the retraining simulation and the 200K run belong to `v2`/`v2.1` and were not repeated.

## Timeline
Week numbers are **1-indexed calendar weeks**, 2024-01-01 to 2024-03-25. `configs/temporal_conventions.md` is canonical.
- Weeks 1–4 baseline, 5–8 observation (features), 9–10 prediction (zero sessions → churn = 1), 11–12 buffer.
- About_to_churn users start to decay in week 6, 7 or 8 and reach their final level in week 9: zero, or 0.15–0.30 for
  partial churners.
- The windows are parameters (`src/windows.py`): give `--obs-start-week` the same value in the feature pipeline, the
  dataset pipeline and the validator.

## Commands
```bash
uv sync                                          # once per checkout
uv run ruff check src/ tests/
GFN_DATA_DIR=<build> OMP_NUM_THREADS=1 uv run pytest -q -rs    # -rs lists every skipped test with its reason
GFN_DATA_DIR=<build> uv run python -m src.dataset.validate     # 32 checks on <build>/raw and <build>/processed

# Spark tests. Spark is not part of the uv environment. On the owner's Mac (Java 11 from Homebrew).
# Without GFN_DATA_DIR they use a sample of data/, or skip that part if data/ is empty
GFN_DATA_DIR=<build> JAVA_HOME=/opt/homebrew/opt/openjdk@11 \
  uv run --no-project --python 3.11 --with pyspark==3.5.6 --with pytest --with pandas --with pyarrow --with numpy \
  python -m pytest -q -rs tests/test_feature_engineering.py tests/test_feature_windows.py tests/test_v3_features_spark.py

# Features of 50,000 users on the owner's Mac
JAVA_HOME=/opt/homebrew/opt/openjdk@11 SPARK_LOCAL_IP=127.0.0.1 \
  PYSPARK_SUBMIT_ARGS="--driver-memory 4g pyspark-shell" \
  uv run --no-project --python 3.11 --with pyspark==3.5.6 --with pandas --with pyarrow --with numpy \
  python -m src.feature_engineering.pipeline --input-dir <build>/raw \
  --output-path <build>/processed/weekly_features.parquet
```
**"All tests pass" can be false.** Two groups skip silently: tests marked `data` when `data/processed/` is missing and
`GFN_DATA_DIR` is not set, and the Spark tests in the uv environment. Always report the skipped tests and why. The data
tests must not be skipped where data exists, and a change to `src/feature_engineering/` needs the Spark command above.

**On macOS set `OMP_NUM_THREADS=1`** for the uv test suite and for training. Without it XGBoost and PyTorch crash each
other in one process (segmentation fault, exit 134 or 139). That is the environment, not your change. The Spark tests do
not need it.

**The `data` tests check `data/` of the checkout they run in, or the build named in `GFN_DATA_DIR`.** `src.dataset.validate`
does not check the churn band. Of the quality columns it checks where they are null and that the values are in a possible
range; it does not calculate them again.

Building features from real data: in the Spark container, or outside it with explicit `--input-dir` and
`--output-path`: with Java 11 as above, or Java 17 as in `docs/full_scale_run.md`. `IMPLEMENTATION_PLAN.md` still says
container only. Run one heavy job (data generation, Spark on full data, training) at a time.

## Conventions
- **Package manager**: uv (`uv add`, `uv sync`), never pip.
- **Commits**: `feat|fix|docs|chore|test|data(scope): message`.
- **Branches**: `feature/…`, `fix/…`, `docs/…`, `chore/…` from `develop`, back through a PR, then `develop` → `main`.
- **PRs**: a finished milestone updates the progress checklist and the dated decision log in `PROJECT_PLAN.md`.
- **Workflow**: explore in a notebook first, then extract to `src/`.
- **Docs**: English, plain words, every number with its range or its limits.

## Where to look
Beyond the required reading, open what the task needs, not everything.

| Question | File |
|---|---|
| Where are we, what is next | `STATUS.md` |
| Why was it decided | `PROJECT_PLAN.md`, decision log |
| Milestones M1–M11 as planned | `IMPLEMENTATION_PLAN.md` |
| How agents work together here | `agents/README.md` |
| How the data is generated; data versions; known generator bugs | `configs/data_design.md` |
| Feature definitions and output formats | `configs/feature_spec.md` |
| Weeks, windows, cutoff rules | `configs/temporal_conventions.md` |
| Phase 4 results | `docs/phase4_results.md` |
| Which model to deploy | `docs/model_comparison_plan.md`, `docs/model_comparison.md` (`v2.1`), `docs/model_comparison_v3.md` (`v3`) |
| 200K users | `docs/full_scale_run.md` |
| Drift and retraining | `docs/phase7_drift.md`, `docs/phase7_retraining.md` |

Code: `src/data_generation/` (Phase 1), `src/feature_engineering/` (Phase 2, PySpark), `src/dataset/` (labels, split,
formats, `validate.py`), `src/models/` (training, `evaluate.py`, comparisons), `src/evaluation/` (SHAP, comparison
report), `src/monitoring/` (drift), `src/windows.py`, `src/paths.py`. The notebooks and `comparison_report.py` have
their own copies of the window boundaries. `notebooks/phase2_feature_engineering_pandas.ipynb` is the Spark pipeline in
pandas, for reference.

## Data schema (5 tables in `raw/`, row counts of `v3`)
- `users` (50K) — user_id, signup_date, subscription_tier, device_type, region, referral_source, age_group, gender, persona
- `session_logs` (3.56M) — session_id, user_id, game_id, start_time, end_time, stream_resolution, avg_latency_ms, avg_fps, total_frame_drops, disconnect_count, input_lag_ms, avg_bitrate_mbps, avg_jitter_ms, packet_loss_rate, exit_type
- `game_catalog` (200) — game_id, game_title, genre, publisher, popularity_tier, supported_max_resolution
- `subscription_events` (37.9K) — event_id, user_id, event_date, event_type, from_tier, to_tier
- `payments` (237.1K) — payment_id, user_id, payment_date, amount_usd, payment_type, payment_method, status, refund_date (new in `v3`)

Free-tier sessions are capped at 60 minutes, but noise is added after the cap: in `v3`, 13,913 of them are AFK sessions
longer than 60 minutes (up to 12 hours) that end as `timeout`. The free tier has 14,992 AFK sessions in all (`timeout` with at
most 10 fps), some as short as 5 minutes, because the user's next session ends them. Do not use the cap as a check.
