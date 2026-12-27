"""Compare the scored models on both new test populations and log the comparison to MLflow.

Reads the scores saved by `src.models.comparison` and applies the rules of
`docs/model_comparison_plan.md`: mean scores over the seeds, 95% ranges, the recommendation, and
how well the models tell churners apart inside `about_to_churn`. No model is loaded, so the report
can be repeated and gives the same numbers.

Run:
  uv run python -m src.evaluation.comparison_report          print, and write results.json
  uv run python -m src.evaluation.comparison_report --log    log the written results to MLflow
Both read and write the saved comparison. `--output-dir DIR` uses a repeated run in DIR instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.models.comparison import (
    DATA_ACCEPTANCE,
    FROZEN_PATH,
    MODEL_SUFFIX,
    OUTPUT_DIR_HELP,
    calibrate,
    model_path,
    output_paths,
    predictions_path,
    scaler_path,
)
from src.models.comparison_config import (
    BASELINE,
    CANDIDATES,
    ENSEMBLE_PARTS,
    HOLDOUT_DIR,
    HOLDOUT_SEEDS,
    INTERVAL,
    LOGREG_PARAMS,
    MARGIN,
    MODELS,
    N_RESAMPLES,
    PREFIX,
    PRIMARY_METRIC,
    RESAMPLING_SEED,
)
from src.models.config import (
    LSTM_PARAMS,
    LSTM_TRAIN_PARAMS,
    MODELS_DIR,
    PROCESSED_DIR,
    XGB_PARAMS,
)
from src.models.data_loaders import load_xgb_split
from src.models.tracking import log_run
from src.paths import RAW_DIR

from .resampling import (
    METRICS,
    ModelScorer,
    difference_samples,
    draw_seeds,
    mean_over_drawn_seeds,
    percentile_range,
    pick_best,
    recommend,
    resample_users,
)

RESULTS_PATH = MODELS_DIR / f"{PREFIX}_results.json"
GROUP = "about_to_churn"
# End of weeks 1-4, as in src/feature_engineering/config.py, which cannot be imported here
# because its package needs pyspark.
BASELINE_END = pd.Timestamp("2024-01-29")


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------

def share_seeds(a: str, b: str) -> bool:
    """True if one of the two is the ensemble and the other is a part of it."""
    return "ensemble" in (a, b) and bool({a, b} & set(ENSEMBLE_PARTS))


def compare_models(
    predictions: pd.DataFrame,  # from _save_scores, indexed by user_id
    in_group: np.ndarray,
    frozen: dict,
    n_resamples: int = N_RESAMPLES,
    n_jobs: int = 2,
) -> dict:
    """Mean scores, 95% ranges and the recommendation for one test population."""
    seeds = frozen["seeds"]
    y = predictions["y_true"].to_numpy()
    scorers = []
    for name in MODELS:
        for seed in seeds:
            p = predictions[f"{name}_seed{seed}"].to_numpy()
            calibration = frozen["models"][name][str(seed)]["calibration"]
            scorers.append(
                ModelScorer(y, p, calibrate(p, calibration), in_group, frozen["train_churn_rate"])
            )

    shape = (len(MODELS), len(seeds), len(METRICS))
    point = np.array([s(np.ones(len(y), dtype=np.int64)) for s in scorers]).reshape(shape)
    samples = resample_users(scorers, len(y), n_resamples, RESAMPLING_SEED, n_jobs)
    samples = samples.reshape(n_resamples, *shape)
    drawn = draw_seeds(n_resamples, len(MODELS), len(seeds), RESAMPLING_SEED)

    scores = {
        name: {
            metric: {
                "mean": float(point[i, :, k].mean()),
                "range": percentile_range(
                    mean_over_drawn_seeds(samples[:, i, :, k], drawn[:, i]), INTERVAL
                ),
                "per_seed": point[i, :, k].tolist(),
            }
            for k, metric in enumerate(METRICS)
        }
        for i, name in enumerate(MODELS)
    }

    def difference(a: str, b: str, metric: str) -> dict:
        i, j, k = MODELS.index(a), MODELS.index(b), METRICS.index(metric)
        one = samples[..., k]
        linked = share_seeds(a, b)
        return {
            "mean": scores[a][metric]["mean"] - scores[b][metric]["mean"],
            "range": percentile_range(difference_samples(one, drawn, i, j, linked), INTERVAL),
            # Reported only; the rule uses "range".
            "range_users_only": percentile_range(
                one[:, i].mean(axis=1) - one[:, j].mean(axis=1), INTERVAL
            ),
            "range_all_same_seeds": percentile_range(
                difference_samples(one, drawn, i, j, True), INTERVAL
            ),
        }

    means = {name: scores[name][PRIMARY_METRIC]["mean"] for name in MODELS}
    best = pick_best(means, CANDIDATES)
    behind = {m: difference(best, m, PRIMARY_METRIC) for m in MODELS if m != best}
    upper_ends = {best: 0.0, **{m: d["range"][1] for m, d in behind.items()}}
    pairs = [(b, a) for i, a in enumerate(MODELS) for b in MODELS[i + 1 :]]  # complex - simple
    return {
        "n_users": len(y),
        "churn_rate": float(y.mean()),
        "scores": scores,
        "best": best,
        "best_minus": behind,
        "recommended": recommend(upper_ends, CANDIDATES, MARGIN),
        "baseline_qualifies": upper_ends[BASELINE] < MARGIN,
        "differences": {
            f"{a} - {b}": {metric: difference(a, b, metric) for metric in METRICS}
            for a, b in pairs
        },
    }


def persona_churn_rates(labels: pd.Series, persona: pd.Series) -> pd.Series:
    return labels.groupby(persona.loc[labels.index]).mean()


def describe_group(
    predictions: pd.DataFrame, persona: pd.Series, train_rates: pd.Series, early_sessions: pd.Series
) -> dict:
    """How well scores recognize `about_to_churn`, and what other information would give.

    `persona` and the number of sessions in weeks 1-4 are used for this analysis only.
    """
    y = predictions["y_true"].to_numpy()
    persona = persona.loc[predictions.index]
    in_group = (persona == GROUP).to_numpy()
    known_group = persona.map(train_rates).to_numpy()
    fewer_sessions = -early_sessions.reindex(predictions.index, fill_value=0).to_numpy()
    score_columns = [c for c in predictions.columns if c != "y_true"]
    recognizes = pd.Series({c: roc_auc_score(in_group, predictions[c]) for c in score_columns})
    return {
        "users": int(in_group.sum()),
        "churn_rate_by_persona": persona_churn_rates(predictions["y_true"], persona).to_dict(),
        "share_of_churners": float(in_group[y == 1].mean()),
        "recognizes_group_roc_auc": recognizes.groupby(
            recognizes.index.str.replace(r"_seed\d+$", "", regex=True)
        ).mean().to_dict(),
        "reference_persona_known_pr_auc": float(average_precision_score(y, known_group)),
        "reference_early_sessions_group_roc_auc": float(
            roc_auc_score(y[in_group], fewer_sessions[in_group])
        ),
    }


def _persona(raw_dir: Path) -> pd.Series:
    users = pd.read_parquet(raw_dir / "users.parquet", columns=["user_id", "persona"])
    return users.set_index("user_id")["persona"]


def report(
    holdout_dir: Path = HOLDOUT_DIR,
    models_dir: Path = MODELS_DIR,
    frozen_path: Path = FROZEN_PATH,
    results_path: Path = RESULTS_PATH,
    train_raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    holdout_seeds: tuple[int, ...] = HOLDOUT_SEEDS,
    n_resamples: int = N_RESAMPLES,
) -> dict:
    """Compare the saved scores. Reads no model and can be repeated with the same result."""
    frozen = json.loads(frozen_path.read_text())
    _, train_labels = load_xgb_split("train", processed_dir)
    train_rates = persona_churn_rates(train_labels, _persona(train_raw_dir))

    results = {
        "data_version": frozen["data_version"],
        "data_acceptance": DATA_ACCEPTANCE,
        "margin": MARGIN,
        "n_resamples": n_resamples,
        "flagged_share": frozen["train_churn_rate"],
        "populations": {},
    }
    for holdout_seed in holdout_seeds:
        raw_dir = holdout_dir / f"seed_{holdout_seed}" / "raw"
        predictions = pd.read_parquet(predictions_path(models_dir, holdout_seed))
        predictions = predictions.set_index("user_id")
        persona = _persona(raw_dir)
        sessions = pd.read_parquet(
            raw_dir / "session_logs.parquet", columns=["user_id", "start_time"]
        )
        early = sessions[sessions["start_time"] < BASELINE_END]
        in_group = (persona.loc[predictions.index] == GROUP).to_numpy()
        y = predictions["y_true"]
        results["populations"][str(holdout_seed)] = {
            **compare_models(predictions, in_group, frozen, n_resamples),
            "reference_constant_brier": float(
                brier_score_loss(y, np.full(len(y), frozen["train_churn_rate"]))
            ),
            "group": describe_group(
                predictions, persona, train_rates, early["user_id"].value_counts()
            ),
        }
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def print_report(results: dict) -> None:
    for holdout_seed, r in results["populations"].items():
        print(f"\n=== {holdout_seed}: {r['n_users']:,} users, churn {r['churn_rate']:.2%} ===")
        table = pd.DataFrame(
            {m: {k: v["mean"] for k, v in s.items()} for m, s in r["scores"].items()}
        ).T
        print(table.round(4).to_string())
        print(f"\nbest: {r['best']}   recommended: {r['recommended']}")
        for model, d in r["best_minus"].items():
            low, high = d["range"]
            print(f"  best - {model:<11} {d['mean']:+.4f}  95% [{low:+.4f}, {high:+.4f}]")
        print(json.dumps(r["group"], indent=2))


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------

def log(
    models_dir: Path = MODELS_DIR,
    frozen_path: Path = FROZEN_PATH,
    results_path: Path = RESULTS_PATH,
) -> list[str]:
    """One MLflow run per model and seed, plus one run with the comparison itself."""
    frozen, results = (json.loads(p.read_text()) for p in (frozen_path, results_path))
    populations = results["populations"]
    settings = {
        "logreg": LOGREG_PARAMS,
        "xgb": XGB_PARAMS,
        "xgb_weekly": XGB_PARAMS,
        "lstm": {**LSTM_PARAMS, **LSTM_TRAIN_PARAMS},
        "ensemble": {"parts": " + ".join(ENSEMBLE_PARTS)},
    }
    tags = {
        "data_version": frozen["data_version"],
        "data_acceptance": DATA_ACCEPTANCE,
        "role": "model-comparison",
        "test_data": f"new populations, generator seeds {', '.join(populations)}",
    }
    run_ids = []
    for name in MODELS:
        for i, seed in enumerate(frozen["seeds"]):
            info = frozen["models"][name][str(seed)]
            fitted = {k: v for k, v in info.items() if k not in ("val", "calibration")}
            files = [model_path(models_dir, name, seed)] if name in MODEL_SUFFIX else [frozen_path]
            if name == "lstm":
                files.append(scaler_path(models_dir))
            test = {
                f"test_{s}": {k: v["per_seed"][i] for k, v in r["scores"][name].items()}
                for s, r in populations.items()
            }
            run_ids.append(
                log_run(
                    model_name=f"{PREFIX}_{name}_seed{seed}",
                    params={**settings[name], **fitted, "random_state": seed},
                    metrics={"val": info["val"], **test},
                    artifacts=files,
                    tags={**tags, "model": name},
                )
            )
    run_ids.append(
        log_run(
            model_name=PREFIX,
            params={"seeds": str(frozen["seeds"]), "margin": MARGIN, "n_resamples": N_RESAMPLES},
            metrics={
                f"test_{s}_mean_{name}": {k: v["mean"] for k, v in r["scores"][name].items()}
                for s, r in populations.items()
                for name in MODELS
            },
            artifacts=[
                frozen_path,
                results_path,
                *(predictions_path(models_dir, int(s)) for s in populations),
            ],
            tags={
                **tags,
                "model": "comparison",
                **{f"best_{s}": r["best"] for s, r in populations.items()},
                **{f"recommended_{s}": r["recommended"] for s, r in populations.items()},
            },
        )
    )
    return run_ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the scored models.")
    parser.add_argument("--log", action="store_true", help="log the written results to MLflow")
    parser.add_argument("--output-dir", type=Path, help=OUTPUT_DIR_HELP)
    args = parser.parse_args(argv)
    paths = output_paths(args.output_dir)
    paths["results_path"] = paths["models_dir"] / RESULTS_PATH.name
    if args.log:
        print(f"{len(log(**paths))} runs logged")
    else:
        print_report(report(**paths))


if __name__ == "__main__":
    main()
