# GFN Churn Prediction

[![CI](https://github.com/Willkczy/gfn-churn-prediction/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/Willkczy/gfn-churn-prediction/actions/workflows/ci.yml)

Which players of a cloud gaming service will stop playing in the next two weeks? This project answers that from end to end:
it generates the data, builds features with PySpark, trains XGBoost and an LSTM, and compares them on new users. Experiment
tracking, drift reports and a retraining simulation run locally.

**The data is synthetic,** modeled after a service like NVIDIA GeForce NOW. The results show how the pipeline and the models
behave, not how real players do. Deployment on AWS is planned, not built.

## Results

Five models, 20 random seeds each, scored **once** on two new populations of 50,000 generated users. About 15% of the users
who still played in the last two weeks churn.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pr_auc_v3_dark.svg">
  <img src="docs/images/pr_auc_v3_light.svg" alt="PR-AUC of five models on two test populations, with 95% ranges that largely overlap">
</picture>

*PR-AUC, mean of 20 seeds. The lines are 95% ranges over test users and seeds.*

| | PR-AUC, population 7778 | PR-AUC, population 8773 | ROC-AUC, 7778 / 8773 |
|---|---|---|---|
| Logistic regression | 0.691 (0.679–0.703) | 0.702 (0.689–0.715) | 0.921 / 0.922 |
| XGBoost | 0.700 (0.687–0.712) | 0.712 (0.700–0.725) | 0.931 / 0.936 |
| XGBoost, weekly values | 0.709 (0.696–0.721) | 0.716 (0.703–0.728) | 0.939 / 0.944 |
| LSTM | 0.711 (0.698–0.724) | 0.717 (0.704–0.730) | 0.947 / 0.948 |
| Ensemble of XGBoost and LSTM | 0.705 (0.692–0.718) | 0.718 (0.705–0.730) | 0.935 / 0.940 |
| *No model: fewest recent sessions* | *0.329* | *0.330* | *0.801 / 0.800* |

- **Every model is far better than a simple rule.** Ranking users by how little they played lately reaches a PR-AUC of 0.33.
- **There is no winner.** The selection rule, fixed beforehand, recommends the LSTM on one population and XGBoost on the other, so
  none is picked.
- **Reading the weeks in order was not shown to help PR-AUC.** XGBoost on the same weekly values and the LSTM are not separated:
  the LSTM is ahead by 0.0022 (−0.0089 to +0.0135) and 0.0011 (−0.0095 to +0.0120). That does not prove they are equally good, and
  in ROC-AUC the LSTM is slightly ahead on both.
- **The models find the group that is leaving, not who in it will leave.** About 78% of the churners belong to one group of users
  whose activity fades. Every model recognizes that group, but inside it none was shown to do better than chance.

Full results and limits: [docs/model_comparison_v3.md](docs/model_comparison_v3.md).

## Can the results be trusted?

Targets are written down before a result is known and never changed afterwards. A miss stays a miss:

| Target, fixed in advance | Result | |
|---|---|---|
| Churn rate of the current data (`v3`) within 13–18% | 13.56% | Met |
| `v3` is neither too easy nor too hard: ROC-AUC of XGBoost within 0.85–0.93 | 0.9311 and 0.9365 | **Missed.** The score is too high: churn is easier to predict here than planned. The data is used anyway, by a recorded decision; that is a waiver, not a pass |
| Phase 4, on the older data `v2`: ensemble precision of at least 0.75, and more recall than XGBoost | Precision 0.717 | **Not met** |

- **New test users.** The settings and checksums of the trained models were committed before the test populations were generated.
  Then the models were scored once.
- **Independent recomputation.** The measures, ranges and recommendations were calculated again from the saved scores with
  separate code, and agree. The training was not repeated.
- **Known leak fixed.** Up to `v2.1`, sessions still running at the prediction time leaked a little of the future into the features.
  `v3` counts only sessions that ended before it. Tests cover the known cases, not every possible leak.

## Limits of synthetic data

- **Nothing here is about real players.** Play drops and disconnects rise for the same users because the generator makes them. A
  model that finds this has found the generator's rules.
- **The users come from four fixed types** (hardcore, regular, casual, about to churn). The type is never a model feature, but
  streaming quality still gives the leaving group away.
- **There is one wave of leaving,** starting in weeks 6–8 of 12.
- **30% of the fading users only play less instead of leaving.** Up to the cutoff the generator treats both kinds alike, which
  limits what any model can reach.
- **Scores of different data versions cannot be compared.** Drift, retraining, SHAP and the 200,000-user run used `v2` or `v2.1` and
  were not repeated on `v3`.

The rest is in [configs/data_design.md](configs/data_design.md), "Known limits".

## How it works

```mermaid
flowchart LR
    A["Generate data<br/>5 tables, Parquet"] --> B["Weekly features<br/>PySpark"]
    B --> C["Labels, split, formats<br/>32 data checks"]
    C --> D["Train<br/>logistic regression, XGBoost,<br/>LSTM, ensemble"]
    D --> E["Compare<br/>two new populations"]
    E --> F["Track<br/>MLflow, local"]
    B --> G["Drift report<br/>Evidently, by hand"]
    C --> H["Retraining<br/>simulation"]
    D -.-> P["Deploy and monitor<br/>AWS (planned)"]
    classDef planned stroke-dasharray: 5 5
    class P planned
```

GitHub Actions runs the linter and the tests that need no generated data.

**Twelve weeks of data, one cutoff.** Features may use nothing that happens after week 8:

| Weeks 1–4 | Weeks 5–8 | Weeks 9–10 | Weeks 11–12 |
|---|---|---|---|
| Baseline of each user | Features | Label: no session at all = churn | Not used for the label; used for drift and retraining |

**Two inputs from the same features.** XGBoost gets one row of 42 features per user, the LSTM four weeks of 38. They cover playtime,
sessions, how activity fades, streaming quality, variety of games and payments.

**Five tables,** row counts of `v3` with 50,000 users:

| Table | Rows | Content |
|---|---|---|
| `users` | 50,000 | Plan, device, region, sign-up |
| `session_logs` | 3.56M | Start, end, game, latency, frame rate, disconnects, how it ended |
| `game_catalog` | 200 | Genre, publisher, popularity |
| `subscription_events` | 37.9K | Upgrades, downgrades, cancellations, renewals |
| `payments` | 237.1K | Amount, method, failures, refunds |

Bad quality has consequences in the data: high latency can end a session early, and a crash can make the user skip the next one.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Java 11 or 17 for Spark (set `JAVA_HOME` if Spark does not find it). This runs 2,000 users through the whole pipeline and takes a
few minutes:

```bash
git clone https://github.com/Willkczy/gfn-churn-prediction.git
cd gfn-churn-prediction
uv sync
export OMP_NUM_THREADS=1        # on macOS, XGBoost and PyTorch crash each other without it

uv run python -m src.data_generation.run_all --scale tiny --output-dir scratch/demo/raw

# Spark is not a dependency of the project, so it runs in an environment of its own
uv run --no-project --python 3.11 --with pyspark==3.5.6 python -m src.feature_engineering.pipeline \
  --input-dir scratch/demo/raw --output-path scratch/demo/processed/weekly_features.parquet

uv run python -m src.dataset.pipeline --raw-dir scratch/demo/raw --processed-dir scratch/demo/processed
uv run python -m src.dataset.validate --raw-dir scratch/demo/raw --processed-dir scratch/demo/processed
uv run python -m src.models.training_smoke --processed-dir scratch/demo/processed
```

The last command trains a small XGBoost model and checks that it is clearly better than guessing. Its scores are not results.

**The full dataset:** use `--scale small` (50,000 users) and add `PYSPARK_SUBMIT_ARGS="--driver-memory 4g pyspark-shell"` for Spark.
`--scale full` generates 200,000 users ([timings](docs/full_scale_run.md)). Without `--output-dir` the data goes to `data/raw/` and
overwrites what is there. Spark also runs in the Dev Container of this repository.

**The model comparison:** the commands are in [docs/model_comparison_v3.md](docs/model_comparison_v3.md), "Reproduce".

**Tests** (on macOS with `OMP_NUM_THREADS=1`, as above):

```bash
uv run ruff check src/ tests/
uv run pytest -m "not data"     # what GitHub runs
uv run pytest -rs               # everything; lists the tests it skips and why
```

The Spark tests need Spark and are skipped here. Their command is in [AGENTS.md](AGENTS.md), "Commands".

## Tracking, drift and retraining

**Experiment tracking.** Every run is tagged with its data version. This view averages the 20 seeds of each model:

![MLflow: average PR-AUC of the five models on both test populations](docs/images/mlflow_v3.png)

```bash
MLFLOW_ALLOW_FILE_STORE=true uv run mlflow ui     # http://127.0.0.1:5000
```

The runs are stored locally and are not in Git. MLflow sends anonymous usage data unless `MLFLOW_DISABLE_TELEMETRY=true` is set.

**Drift** ([details](docs/phase7_drift.md)). The report compares the features of two time windows. In the `v2.1` data, 31 of 50 columns
changed between weeks 7–8 and 11–12, all because of users who left, a game event and the calendar. It gave no false alarm on
unchanged data and found a latency increase of 10%, but not one of 5%.

<img src="docs/images/drift_report.png" alt="Evidently report: 31 of 50 columns drifted" width="620">

**Retraining** ([details](docs/phase7_retraining.md)). A model trained two weeks later ranks users better, but it should not replace the
old one as it is: at its threshold it finds none of the churners who are still playing. Most churners in its window had already
stopped, which makes the ranking look better than it is.

## Status

- [x] Synthetic data, features, dataset with checks
- [x] XGBoost, LSTM and ensemble (Phase 4 target not met), SHAP for XGBoost
- [x] Model comparison on new populations, last on `v3`
- [x] MLflow, CI, drift report, retraining simulation, a run with 200,000 users
- [ ] Deployment on AWS with Terraform, then monitoring of the deployed model

[STATUS.md](STATUS.md) has the current state and the next step.

## Where to find what

| | |
|---|---|
| `src/` | `data_generation`, `feature_engineering`, `dataset`, `models`, `evaluation`, `monitoring` |
| `tests/` | Unit tests, and checks of the generated data (marked `data`) |
| `notebooks/` | Exploration and Phase 2–4 analysis |
| `configs/` | [Data design](configs/data_design.md), [features](configs/feature_spec.md), [time windows](configs/temporal_conventions.md) |
| `docs/` | [Comparison on `v3`](docs/model_comparison_v3.md), [on `v2.1`](docs/model_comparison.md), [Phase 4 and SHAP](docs/phase4_results.md), [200,000 users](docs/full_scale_run.md), [drift](docs/phase7_drift.md), [retraining](docs/phase7_retraining.md) |
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | Phases and the log of all decisions |
| `agents/`, `tasks/`, [AGENTS.md](AGENTS.md) | How AI agents write and check the work in this repository, with the criteria and the log of each milestone |

`data/`, `models/` and `mlruns/` are generated and not in Git.

## Background

The project recreates and extends a churn prediction system from a research collaboration between Taiwan Mobile and NTU (January to June
2024).

## License

For educational and portfolio purposes.
