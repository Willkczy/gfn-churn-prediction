# GFN Churn Prediction

An end-to-end machine learning pipeline for predicting user churn on a cloud gaming streaming platform (modeled after NVIDIA GeForce NOW). It covers everything from synthetic data generation to local MLOps (CI, experiment tracking, drift reports, a retraining simulation). Deployment on AWS is planned, not built.

## Motivation

This project recreates and extends a real-world churn prediction system originally developed in a research collaboration between Taiwan Mobile and NTU (Jan–Jun 2024). The goal is to build a complete, production-grade ML pipeline that can be understood, reproduced, and extended by anyone.

## Key Highlights

- **Dual-model framework**: XGBoost for interpretable feature analysis + LSTM for capturing sequential behavior patterns across 4-week windows
- **Realistic synthetic data**: 3.5M+ streaming sessions generated with persona-driven behavior, dynamic causal relationships (e.g., poor streaming quality → early session termination), and injected noise/outliers
- **42 engineered features** (flat per-user format) from session patterns, engagement decay, streaming quality, game diversity, playtime volatility, and payment behavior — plus a 4-week sequential tensor (38 features/week) for the LSTM
- **SHAP-based explainability** to translate model insights into actionable product retention strategies *(SHAP on the XGBoost baseline is done; it describes synthetic data, so the insights are about the model, not real users)*
- **MLOps, local part**: CI with GitHub Actions, a training smoke test, feature drift reports with Evidently, and a retraining simulation. *Planned — Phase 6:* SageMaker deployment and infrastructure as code with Terraform

## Architecture

Target architecture — stages through dataset construction, model training (XGBoost, LSTM, ensemble), and local MLflow tracking are built. Drift reports run locally and by hand; AWS deployment and monitoring of a deployed model are planned.

```
Synthetic Data ──→ PySpark Feature ──→ Dataset ──→ Model Training ──→ AWS Deployment
 Generation         Engineering       Construction  (XGBoost+LSTM)    (SageMaker)
     │                                                   │                  │
     │                                              MLflow Tracking    Monitoring
     │                                                                (Evidently AI)
     └── 5 tables ──────────────────────────────────── CI/CD (GitHub Actions) ──┘
```

## Data Overview

The pipeline generates 5 relational tables simulating a cloud gaming streaming service:

| Table | Description | Rows (small) | Key Characteristics |
|---|---|---|---|
| `users` | User profiles with demographic info | 50K | 4 behavioral personas, Taiwan county regions |
| `session_logs` | Streaming session records | 3.56M | Causal quality→duration impact, noise injection |
| `game_catalog` | Game metadata | 200 | Popularity power law distribution |
| `subscription_events` | Plan changes (upgrade/downgrade/cancel) | 37.9K | Temporally-biased toward churn patterns |
| `payments` | Transaction records | 237.1K | Persona-driven failure/refund rates |

The row counts are those of data version `v3`. It missed its AUC band (XGBoost ROC-AUC 0.9311 and 0.9365 on two new test populations, band 0.85–0.93). The owner waived that on 2026-12-29; a waiver is not a pass. See [docs/model_comparison_v3.md](docs/model_comparison_v3.md).

Data generation supports three scales — `tiny` (2K users) for the CI smoke test, `small` (50K users) for fast development iteration and `full` (200K users, 14.3M sessions) for PySpark practice at realistic scale. Timings and results of the full run are in [docs/full_scale_run.md](docs/full_scale_run.md).

## Tech Stack

| Layer | Technology | Status |
|---|---|---|
| Data Generation | Python, NumPy, Pandas, Faker | ✅ Implemented |
| Storage | Parquet (local) | ✅ Implemented (S3 planned) |
| Feature Engineering | PySpark (Docker Spark cluster) | ✅ Implemented |
| ML Training | XGBoost, scikit-learn | ✅ Baseline trained |
| ML Training | PyTorch (LSTM) | ✅ Implemented |
| ML Training | Ensemble (weighted average) | ✅ Implemented (success criterion not met) |
| Explainability | SHAP | ✅ XGBoost baseline |
| Experiment Tracking | MLflow (local file store) | ✅ Implemented |
| Containerization | Docker | ✅ Spark dev environment |
| Model Serving | AWS SageMaker | Planned (Phase 6) |
| Testing | pytest, ruff | ✅ Implemented |
| CI/CD | GitHub Actions | ✅ Lint + unit tests on push/PR; training smoke test, started by hand |
| Infrastructure | Terraform | Planned (Phase 6) |
| Monitoring | Evidently AI | ✅ Drift report between two windows, run by hand |
| Monitoring | AWS CloudWatch | Planned (needs Phase 6) |

## Project Structure

```
gfn-churn-prediction/
├── src/
│   ├── data_generation/       # Phase 1: Synthetic data generators
│   ├── feature_engineering/   # Phase 2: PySpark feature pipeline (runs in the Spark dev container)
│   ├── dataset/               # Phase 3: Labeling, splitting, XGBoost/LSTM formatting
│   ├── models/                # Phase 4: XGBoost, LSTM, ensemble, shared evaluation
│   ├── evaluation/            # SHAP analysis, model comparison report
│   ├── monitoring/            # Phase 7: feature drift between two windows (Evidently)
│   ├── serving/               # Inference scripts (planned — Phase 6)
│   ├── paths.py               # Shared data/model folder locations
│   └── windows.py             # Baseline / observation / prediction windows
├── data/
│   ├── raw/                   # Generated synthetic data (parquet, gitignored)
│   └── processed/             # Weekly features + train/val/test splits (gitignored)
├── models/                    # Trained model artifacts + metrics (gitignored)
├── mlruns/                    # MLflow runs (gitignored)
├── notebooks/                 # Phase-by-phase EDA, development, and validation notebooks
├── configs/                   # Canonical docs: data design, feature spec, temporal conventions
├── docs/                      # Results write-ups (Phase 4, model comparison, full scale, drift, retraining)
├── tests/                     # Unit tests (pytest) + data-invariant checks (marked `data`)
├── .github/workflows/         # CI: ruff lint + unit tests on push/PR; training smoke test by hand
├── infrastructure/
│   └── docker/                # Spark dev cluster (terraform/ planned for Phase 6)
├── agents/                    # How AI agents work together on a milestone, task templates
├── tasks/                     # Spec, acceptance criteria and log of each milestone
├── STATUS.md                  # One page: current state, next step, open decisions
├── AGENTS.md                  # Rules for every coding agent (CLAUDE.md imports it)
├── PROJECT_PLAN.md            # Phases, progress checklist, decision log
├── DEVELOPMENT_PLAN.md        # Evidence-based roadmap (from repo audit)
├── IMPLEMENTATION_PLAN.md     # Milestone-by-milestone execution plan
└── pyproject.toml             # Dependencies (managed with uv)
```

Planned but not yet present: `infrastructure/terraform/` (see [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)).

## Getting Started

### Prerequisites

- Python 3.12+ (the Spark dev container has its own Python 3.11)
- [uv](https://docs.astral.sh/uv/) for package management

### Setup

```bash
git clone https://github.com/<your-username>/gfn-churn-prediction.git
cd gfn-churn-prediction
uv sync
```

### Generate Synthetic Data

```bash
# Small scale (50K users, ~3.5M sessions) — takes ~3 minutes
uv run python -m src.data_generation.run_all

# Full scale (200K users, 14.3M sessions) — for Spark practice. Without --output-dir it overwrites data/raw/
uv run python -m src.data_generation.run_all --scale full --output-dir data/full/raw
```

Generated data is saved to `data/raw/` in Parquet format. `--seed` and `--output-dir` change the random seed and the target folder. The `SCALE` and `SEED` environment variables still work; a flag wins over its variable.

### Feature Engineering & Dataset Construction

Feature engineering uses PySpark and runs inside the Docker Spark dev container (open the repo in a Dev Container, or start `infrastructure/docker/docker-compose.yml`):

```bash
# Inside the Spark container — writes data/processed/weekly_features.parquet
python -m src.feature_engineering.pipeline
```

The defaults are the container's paths; `--input-dir` and `--output-path` point it elsewhere.

Dataset construction (labels, splits, model-ready formats) runs locally from the repo root:

```bash
# Writes xgboost_/lstm_ train/val/test files to data/processed/
uv run python -m src.dataset.pipeline

# Checks weekly features and splits: PASS/FAIL per check, exit code 1 if any fails
uv run python -m src.dataset.validate
```

Both read `data/raw/` and `data/processed/` by default; `--raw-dir` and `--processed-dir` select other folders.

The time windows are options of the feature and the dataset pipeline, e.g. `--obs-start-week 7` for everything two weeks later; give the validator the same value. The default is the standard dataset. See [configs/temporal_conventions.md](configs/temporal_conventions.md).

You can also generate individual tables:

```bash
uv run python -m src.data_generation.generate_game_catalog
uv run python -m src.data_generation.generate_users
uv run python -m src.data_generation.generate_session_logs
uv run python -m src.data_generation.generate_subscription_events
uv run python -m src.data_generation.generate_payments
```

### Experiment Tracking

Training runs are logged to a local MLflow store in `mlruns/` (experiment `gfn-churn`). Each run is tagged with `data_version`, so results on different generations of the synthetic data can be told apart. Run from the repo root:

```bash
# Browse runs at http://127.0.0.1:5000 (Ctrl+C to stop)
MLFLOW_ALLOW_FILE_STORE=true uv run mlflow ui

# One-time: log the saved XGBoost v1 baseline without retraining.
# It reads models/xgboost_v1*, which the notebook no longer writes (it now trains xgboost_v2).
uv run python -m src.models.backfill_v1
```

MLflow 3.x refuses to open a local file store unless `MLFLOW_ALLOW_FILE_STORE=true` is set. Training code sets it automatically; the `mlflow ui` command needs it spelled out. MLflow also sends anonymous usage data by default; set `MLFLOW_DISABLE_TELEMETRY=true` to turn that off.

### Monitoring & Retraining

```bash
# HTML report: which model features changed between two windows? Both need the same number of weeks
uv run python -m src.monitoring.drift_report --reference REF.parquet --current CUR.parquet
```

- **Drift** ([docs/phase7_drift.md](docs/phase7_drift.md)): 31 of 50 columns differ between weeks 7–8 and 11–12. All of it comes from users who left, a game event and the calendar. With 25,000 users on each side the report gives no false alarm on unchanged data and finds a latency increase of 10%, but not one of 5%. With few users, and for rare events such as downgrades, it is much less reliable.
- **Retraining** ([docs/phase7_retraining.md](docs/phase7_retraining.md)): a model trained two weeks later ranks better, but mostly because 72% of the churners in its window had already stopped playing. At the threshold chosen on all users it finds none of those who were still playing, so it must not be used with that threshold. With the same number of flags it finds more of them than the old model, and about as many as a rule without a model.
- **Training smoke test** ([.github/workflows/training-smoke.yml](.github/workflows/training-smoke.yml)): 2,000 users through the whole pipeline and a short XGBoost fit with a sanity floor. Started by hand.

### Tests & Lint

```bash
uv run ruff check src/ tests/     # lint
uv run pytest                     # full suite (data-invariant tests skip if data/processed/ is absent)
uv run pytest -m "not data"       # unit tests only (what CI runs)
```

## Roadmap

- [x] **Phase 1** — Synthetic data generation (v0.1.0)
- [x] **Phase 2** — Feature engineering with PySpark
- [x] **Phase 3** — Dataset construction (labeling, train/val/test split)
- [x] **Phase 4** — Model training (XGBoost, LSTM and ensemble done; closed on 2026-12-26 without meeting the target). The pre-registered success criterion was not met: ensemble test precision 0.717, needed 0.75. The hardened v2 data also missed its difficulty target: test AUC 0.9400, planned 0.85–0.93. The owner accepted the data anyway at CHECKPOINT 3 (2026-12-25); that is a waiver, not a pass. See [docs/phase4_results.md](docs/phase4_results.md)
- [x] **Phase 5** — Experiment tracking with MLflow
- [ ] **Phase 6** — AWS deployment (SageMaker, S3, ECR)
- [ ] **Phase 7** — MLOps: training smoke test, drift report and retraining simulation are done locally. Open: schedules, monitoring of a deployed model (needs Phase 6)

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for progress detail and the decision log, and [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the milestone-by-milestone execution plan.

## License

This project is for educational and portfolio purposes.