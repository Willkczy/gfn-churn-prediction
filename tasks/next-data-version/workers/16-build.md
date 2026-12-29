Build the real dataset of data version `v3` (50,000 users, generator seed 42) and check it against the acceptance criteria. Nothing is trained in this task.

**Read first:** `AGENTS.md`; `tasks/next-data-version/acceptance.md`; "Environment" in `tasks/next-data-version/spec.md`.

This is the one real build. Its results are measured once and never repaired: **no code changes, no other seed, no second try because of a result.** If a command fails for a technical reason, stop and ask.

**Build** into `scratch/v3/` of your worktree (`raw/` and `processed/`), one step after the other, each with its log in `scratch/v3/logs/`:
```bash
uv run python -m src.data_generation.run_all --scale small --seed 42 --output-dir scratch/v3/raw
# Spark, with the settings below
python -m src.feature_engineering.pipeline --input-dir scratch/v3/raw --output-path scratch/v3/processed/weekly_features.parquet
uv run python -m src.dataset.pipeline --raw-dir scratch/v3/raw --processed-dir scratch/v3/processed
uv run python -m src.dataset.validate --raw-dir scratch/v3/raw --processed-dir scratch/v3/processed
```
`--scale small` gives 50,000 users (corrected on 2026-12-28 after a question of the worker, before anything was built). For Spark use the `uv run --no-project …` prefix of the Spark command in `AGENTS.md`, with
`JAVA_HOME=/opt/homebrew/opt/openjdk@11 PYSPARK_SUBMIT_ARGS="--driver-memory 4g pyspark-shell" SPARK_LOCAL_IP=127.0.0.1`.

When the build is complete, write the SHA-256 of all its files to `scratch/v3/checksums.txt` and make `raw/` and `processed/` read-only.

**Then check,** each with its raw output in `scratch/evidence/`. `B` is the absolute path of `scratch/v3`:

| Criterion | How |
|---|---|
| C1 | `uv run ruff check src/ tests/`, and the uv suite with `GFN_DATA_DIR=$B OMP_NUM_THREADS=1`, `-q -rs`. Split it into 3 or 4 parts that together hold every test file, and run them at the same time. Only the 3 Spark files may be skipped |
| C2 | the validator, 32 checks |
| C3, C10 | the C10 Spark tests with `GFN_DATA_DIR=$B`: `tests/test_feature_engineering.py tests/test_feature_windows.py tests/test_v3_features_spark.py`. Nothing skipped. Run it alone, not next to the uv suite |
| C4–C9 | the `tests/test_v3_*.py` files, part of the runs above. Say which test covers which criterion |
| C11 | the steps of `.github/workflows/training-smoke.yml`, in a new folder from `mktemp -d` in `scratch/`. Floors unchanged |
| R1a | churn rate of all 50,000 users, counted from `raw/`: no session with a start in 2024-02-26 to 2024-03-10. Band 13–18% |
| R1b | churn rate of the predicted users in each of train, val and test. Band 12–18% |

If R1a or R1b is outside its band, or a test fails, report it as it is and stop. That is a result, not a failed task. Do not look for a cause in the generator, and do not change anything.

**You may write** only in `scratch/` of your worktree. No commits.
**Do not** train the comparison models, do not generate any population with another seed, do not touch `data/`, `models/` or `docs/`.

**Speed:** one heavy job at a time (generation, Spark), but run the parts of the uv suite together. No `rm -rf`.

**Report,** at most 300 words: the absolute path of the build and the SHA-256 of `checksums.txt`; the commit you built from; a table with each criterion, the result and its evidence file; R1a and R1b with two decimals and the number of users; the timings; what you did not verify; what you noticed.
