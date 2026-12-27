# Full-Scale Run: 200K Users (M9)

Run on 2026-12-27. `data/raw` and `data/processed` were not touched: everything went to new folders.

## Outcome

- **The pipeline handles 200,000 users (14,287,347 sessions) on one 4-CPU machine.** Spark needed no tuning. The
  session generator did not fit in memory and had to be changed.
- **The data keeps its shape.** Churn is 13.75% (band 13–18%; 13.62% with 50K users) and all 27 validation checks pass.
- **Four times the users make XGBoost better:** test PR-AUC 0.733 against 0.709, a difference of +0.024 with a 95%
  range of +0.014 to +0.035.
- **The data is still easier than planned.** v2 missed its AUC band (test 0.9400, band 0.85–0.93); the owner waived
  that, it did not pass. This data comes from the same generator, and the 200K models have test ROC-AUC 0.956.

## Timings

Wall-clock time, with nothing else heavy running unless noted.

| Stage | 50K users | 200K users | Ratio | Peak memory, 200K |
|---|---|---|---|---|
| Generate raw data | 1,180 s (20 min) | 5,008 s (83 min) | 4.2× | 5.4 GB |
| Spark features (driver 4 GB) | 122 s | 244 s | 2.0× | 4.9 GB |
| Labels, splits, formatting | 12 s | 47 s | 3.8× | 1.6 GB |
| Validation (27 checks) | 2 s | 7 s | 3.0× | 1.0 GB |

**Machine:** Google Cloud VM, Intel Xeon 2.20 GHz, 4 virtual CPUs on 2 physical cores, 15.6 GB memory, no swap.
Python 3.12, Spark 3.5.6, Java 17. **This is not the project's Docker environment**: Docker was not available, so
Spark ran directly on the machine with the same versions.

**How busy the machine was.** Other jobs share it, so their CPU use was recorded for every stage. In the table it
was 0.1–0.7 of the 4 CPUs.

- **Generation, 200K:** other jobs used most of the CPUs for the first 10 minutes or so; after that it took a steady
  115 s per 5,000 users. A repeat on the quiet machine was cut off at 145,000 users by a restart, at the same speed.
  Without the busy start, the whole run would take about 80 minutes (estimated).
- **Spark, 50K:** the first run took 148 s while other jobs used most of the CPUs. The table has the repeat.

## Spark

| Driver memory | Time | Peak memory of the process | Spilled to disk | Garbage collection |
|---|---|---|---|---|
| 2 GB | 257 s | 2.7 GB | 0.55 GB | 2.4% of task time |
| **4 GB (default here)** | **244 s** | 4.9 GB | 0.15 GB | 1.8% |
| 8 GB | 239 s | 9.0 GB | 0.11 GB | 1.6% |

One run each. All three give the same features. No task failed and nothing ran out of memory.

- **Memory is not the limit.** Four times the driver memory saves 7% of the time.
- **Fixed work explains why 4× the users take only 2× the time.** Both runs have about 65 stages and 800 tasks. With
  50K users the tasks are short and about 2.9 run at once on average; with 200K it is 3.5 of 4.
- **Partitions:** Spark plans 200 shuffle partitions and merges them at run time (adaptive query execution), so most
  stages have 1–5 tasks. The heaviest stage has 5 tasks of about 41 s each on 4 CPUs, so one of them runs alone.
  Their times are almost equal: no user group is much larger than the others.
- **200 small output files.** The last stages keep 200 partitions, so `weekly_features.parquet` is a folder of 200
  files of about 0.5 MB. That is harmless here, but it is the first thing to change for a larger run.
- **The pipeline never uses the Spark cluster.** `src/feature_engineering/pipeline.py` sets `local[*]`, so it runs
  inside one process in Docker as well, and the two workers in `docker-compose.yml` stay idle. These numbers say
  nothing about a run on several machines.

## The source change

`generate_session_logs` kept every session as a Python dict until the end, about 1.4 KB each (measured with 2,500
and 5,000 users). For 14.3M sessions that is about 20 GB. It now converts them to a table every 5,000 users.

The output is the same. All five tables for 50K users, generated again with the new code, are byte for byte the files
in `data/raw`, and tests check that the chunk size makes no difference. The whole 200K generation peaked at 5.4 GB.

Generation stays the slowest stage by far. All users share one random stream, so it cannot run in parallel without
changing the data.

## Does more data help?

The rules below were committed (`f9db8e9`) before the 200K-user data existed and before any model was trained on it.
The result follows them.

**Question:** does XGBoost get better with four times the users? Settings are the unchanged `XGB_PARAMS`; there is
no hyperparameter search. This does not re-test Phase 4, whose criterion stays **not met**.

**Data:** 200,000 users, generator seed 42, split 70/15/15 as always: about 140,000 train, 30,000 val, 30,000 test.
Seed 42 also gives the same hot event weeks (8 and 9) as the 50K data.

| Group | Trained on | Early stopping on | Models |
|---|---|---|---|
| `full` | all train users | all val users | 5 seeds |
| `quarter` | one of four separate quarters of train, about 35,000 users | the matching quarter of val, about 7,500 | 4 quarters × 5 seeds |
| `quarter_full_val` | the same quarters of train | all val users | 4 quarters × 5 seeds |

- A `quarter` is what a 50K-user project has. Four of them show how much the result depends on which users are
  drawn, which the earlier comparisons could not show.
- `quarter_full_val` is only there to explain a difference: the larger val set also makes early stopping steadier.
- Seeds are 42, 0, 1, 2, 3, as before. Every seed and every quarter counts.
- All models are scored once, on the same 30,000 test users.

**Primary measure:** mean PR-AUC of `full` minus mean PR-AUC of `quarter`, with a 95% range from 2,000 resamples
of the test users (the same for both groups), the seeds and the quarters.

| 95% range | Verdict |
|---|---|
| entirely above 0 | more data helps |
| entirely below 0 | more data hurts |
| includes 0 | no difference shown |

The size is read against 0.01, the margin of `docs/model_comparison_plan.md`: a gain below that would not have
changed the model choice there.

**Also reported, without effect on the verdict:** ROC-AUC; recall when flagging as many users as the train churn
rate; the number of trees; recall and precision at the val threshold for precision ≥ 0.75. That last pair is
unstable (see "Independent check" in `docs/phase4_results.md`).

**Known limits:** four quarters give only a rough picture of the draw of train users. Everybody comes from one
generator run and one period, so a new period, which hurt XGBoost most in `docs/model_comparison.md`, is not
tested. v2 missed its AUC band (test 0.9400, band 0.85–0.93); the owner waived that, it did not pass, and the
200K data uses the same generator.

### Result

**Verdict: more data helps.** The whole range is also above 0.01.

| 30,002 test users | `full` | `quarter` | `quarter_full_val` |
|---|---|---|---|
| Models | 5 | 20 | 20 |
| **PR-AUC**, mean | **0.733** | 0.709 | 0.717 |
| PR-AUC, lowest–highest | 0.729–0.735 | 0.689–0.723 | 0.696–0.726 |
| ROC-AUC, mean | 0.956 | 0.953 | 0.954 |
| Recall when flagging 13.75% of the users | 0.746 | 0.738 | 0.741 |
| Trees, lowest–highest | 107–167 | 9–248 | 19–204 |

| Difference | PR-AUC | 95% range |
|---|---|---|
| **`full` − `quarter`** | **+0.024** | **+0.014 to +0.035** |
| `full` − `quarter_full_val` (more training users only) | +0.016 | +0.008 to +0.024 |
| `quarter_full_val` − `quarter` (larger val set only) | +0.008 | −0.001 to +0.020 |

- **Even the weakest `full` model beats the best `quarter` model** (0.729 against 0.723).
- **More training users help on their own.** For the larger val set alone, no difference is shown.
- **The seed matters less with more data.** The five `full` models are within 0.006; the 20 `quarter` models spread
  over 0.034, and one of them stopped after 9 trees.
- **The gain is mostly at the top of the ranking.** Flagging a fixed share of users finds only 0.7 points more churners.
- **Fixed-precision recall stays fragile.** With the val threshold for precision ≥ 0.75, the `full` models have test
  recall 0.74–0.75 and precision 0.744–0.747. The `quarter` models range from 0.02 to 0.79 in recall.

**What this does not say:**

- Not that XGBoost now matches the LSTM. The LSTM was not trained on this data, and these scores cannot be compared
  with other pages, because the test users differ.
- Not that the Phase 4 criterion is met. It stays **not met**.
- Not why more users help. More trees and better trees were not separated.

Recomputed from the saved scores with scikit-learn and a separate resampling: same means, range +0.014 to +0.035.

## Reproduce

`.gitignore` does not cover `data/full/`, so do not `git add` it. Move it out of `data/` when you are done.

```bash
uv run python -m src.data_generation.run_all --scale full --seed 42 --output-dir data/full/raw
# in the Spark environment
python -m src.feature_engineering.pipeline --input-dir data/full/raw --output-path data/full/processed/weekly_features.parquet
uv run python -m src.dataset.pipeline --raw-dir data/full/raw --processed-dir data/full/processed
uv run python -m src.dataset.validate --raw-dir data/full/raw --processed-dir data/full/processed
uv run python -m src.models.full_scale --processed-dir data/full/processed   # refuses to score twice
uv run python -m src.models.full_scale --log                                 # MLflow, data_version=v2.1-full
```

Models, scores and results: `models/xgboost_v2_1_full_*`. MLflow: five runs with the tag `role=full-scale`.
