"""Compare the scored models on both new test populations and log the comparison to MLflow.

Reads the scores saved by `src.models.comparison` and applies the rules of
`docs/model_comparison_plan.md`: mean scores over the seeds, 95% ranges, the recommendation, and
how well the models tell churners apart inside `about_to_churn`. No model is loaded, so the report
can be repeated and gives the same numbers.

Run:
  uv run python -m src.evaluation.comparison_report          print, and write results.json
  uv run python -m src.evaluation.comparison_report --log    log the written results to MLflow
Both read and write the saved comparison on v2.1. `--output-dir DIR` uses a repeated run in DIR instead.

With `--comparison v3` the data is named on the command line, see `src/models/comparison.py`; `--log` needs
none. That report also has the verdicts R2 (AUC band) and R4 (LSTM against XGBoost on weekly values) of
`tasks/next-data-version/acceptance.md`, and a reference without a model: fewest sessions in weeks 7-8.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.models.comparison import (
    MODEL_SUFFIX,
    add_arguments,
    calibrate,
    check_holdout_seeds,
    data_dirs,
    model_path,
    output_paths,
    predictions_path,
    read_frozen,
    require_arguments,
    require_training_data,
    scaler_path,
)
from src.models.comparison_config import (
    AUC_BAND,
    AUC_BAND_MODEL,
    BASELINE,
    CANDIDATES,
    ENSEMBLE_PARTS,
    HOLDOUT_DIR,
    INTERVAL,
    LOGREG_PARAMS,
    MARGIN,
    MODELS,
    N_RESAMPLES,
    PRIMARY_METRIC,
    RESAMPLING_SEED,
    SEPARATION_PAIR,
    V2_1,
    Comparison,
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

GROUP = "about_to_churn"
# End of weeks 1-4, as in src/feature_engineering/config.py, which cannot be imported here
# because its package needs pyspark.
BASELINE_END = pd.Timestamp("2024-01-29")
RECENT_WEEKS = (pd.Timestamp("2024-02-12"), pd.Timestamp("2024-02-26"))  # weeks 7-8, end exclusive
PREDICTION_END = pd.Timestamp("2024-03-11")  # end of weeks 9-10, exclusive


def results_path_in(models_dir: Path, setup: Comparison = V2_1) -> Path:
    return models_dir / f"{setup.prefix}_results.json"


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


# ---------------------------------------------------------------------------
# Only for v3: R2, R4 and the reference of R5 (tasks/next-data-version/acceptance.md)
# ---------------------------------------------------------------------------

def auc_band_verdict(means: dict[str, float]) -> dict:
    """R2. `means`: ROC-AUC of `AUC_BAND_MODEL`, mean of the seeds, per population."""
    low, high = AUC_BAND
    inside = {population: low <= mean <= high for population, mean in means.items()}
    return {
        "model": AUC_BAND_MODEL, "band": list(AUC_BAND), "roc_auc": means, "inside": inside,
        "met": all(inside.values()),
    }


def separation_verdict(differences: dict[str, dict]) -> dict:
    """R4. `differences`: {population: {"mean": .., "range": (low, high)}} in PR-AUC."""
    ranges = [d["range"] for d in differences.values()]
    above, below = all(low > 0 for low, _ in ranges), all(high < 0 for _, high in ranges)
    first, second = SEPARATION_PAIR
    return {
        "difference": f"{first} - {second}",
        "metric": PRIMARY_METRIC,
        "populations": {p: {k: d[k] for k in ("mean", "range")} for p, d in differences.items()},
        "verdict": "separated" if above or below else "not separated",
        "higher": first if above else second if below else None,
    }


def score_fewest_sessions(
    y: pd.Series, recent_sessions: pd.Series, in_group: np.ndarray, share: float,
    n_resamples: int = N_RESAMPLES,
) -> dict:
    """R5: users ranked by "fewest sessions in weeks 7-8", without any model.

    Only a reference: it is not one of `MODELS`, so the rule cannot recommend it. The range covers the
    users only, there is no seed. The users drawn are the same as for the models. There is no
    Brier score, because a number of sessions is not a probability.
    """
    score = -recent_sessions.loc[y.index].to_numpy(dtype=float)  # every predicted user has some
    scorer = ModelScorer(y.to_numpy(), score, score, in_group, share)
    point = scorer(np.ones(len(y), dtype=np.int64))
    samples = resample_users([scorer], len(y), n_resamples, RESAMPLING_SEED)[:, 0]
    return {
        metric: {
            "value": float(point[k]), "range_users_only": percentile_range(samples[:, k], INTERVAL)
        }
        for k, metric in enumerate(METRICS)
        if not metric.startswith("brier")
    }


def add_v3_results(results: dict) -> None:
    """The verdicts over both populations, and in `data_acceptance` whether the band was met."""
    populations = results["populations"]
    band = auc_band_verdict(
        {p: r["scores"][AUC_BAND_MODEL]["roc_auc"]["mean"] for p, r in populations.items()}
    )
    pair = " - ".join(SEPARATION_PAIR)
    results["auc_band"] = band
    results["separation"] = separation_verdict(
        {p: r["differences"][pair][PRIMARY_METRIC] for p, r in populations.items()}
    )
    found = ", ".join(f"{mean:.4f} on {p}" for p, mean in band["roc_auc"].items())
    results["data_acceptance"] = (
        f"AUC band {AUC_BAND[0]}-{AUC_BAND[1]} {'met' if band['met'] else 'missed'} "
        f"on the new populations (R2): {found}"
    )


def _sessions_of(raw_dir: Path, y: pd.Series, setup: Comparison) -> pd.DataFrame:
    """The raw sessions, only if they belong to the users with the labels `y`.

    Every population has the same user_ids, so another folder would go unnoticed. Its sessions do not
    give the same labels, though.
    """
    sessions = pd.read_parquet(raw_dir / "session_logs.parquet", columns=["user_id", "start_time"])
    start = sessions["start_time"]
    first, cutoff = RECENT_WEEKS
    later = sessions.loc[(start >= cutoff) & (start < PREDICTION_END), "user_id"]
    wrong = int((y.astype(bool) == y.index.isin(later)).sum())
    if setup.is_v3:
        recent = sessions.loc[(start >= first) & (start < cutoff), "user_id"]
        wrong += int((~y.index.isin(recent)).sum())
    if wrong:
        raise ValueError(f"{raw_dir} does not belong to these users: {wrong:,} do not match")
    return sessions


def _persona(raw_dir: Path) -> pd.Series:
    users = pd.read_parquet(raw_dir / "users.parquet", columns=["user_id", "persona"])
    return users.set_index("user_id")["persona"]


def report(
    holdout_dir: Path = HOLDOUT_DIR,
    models_dir: Path = MODELS_DIR,
    frozen_path: Path | None = None,  # None = where `setup` keeps it
    results_path: Path | None = None,  # None = in `models_dir`
    train_raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    holdout_seeds: tuple[int, ...] | None = None,  # None = those of `setup`
    n_resamples: int = N_RESAMPLES,
    setup: Comparison = V2_1,
) -> dict:
    """Compare the saved scores. Reads no model and can be repeated with the same result."""
    holdout_seeds = check_holdout_seeds(holdout_seeds, setup)
    frozen = read_frozen(frozen_path or setup.frozen_path, setup)
    files = [predictions_path(models_dir, s, setup) for s in holdout_seeds]
    missing = [p.name for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Not scored yet: {missing}. If `score` was interrupted, run it again")
    _, train_labels = load_xgb_split("train", processed_dir)
    require_training_data(processed_dir, train_labels, frozen)
    _sessions_of(train_raw_dir, train_labels, setup)
    train_rates = persona_churn_rates(train_labels, _persona(train_raw_dir))

    results = {
        "data_version": frozen["data_version"],
        "data_acceptance": setup.data_acceptance,
        "margin": MARGIN,
        "n_resamples": n_resamples,
        "flagged_share": frozen["train_churn_rate"],
        "populations": {},
    }
    # Check all raw data first: the resampling of one population takes minutes.
    data = {}
    for holdout_seed in holdout_seeds:
        raw_dir = holdout_dir / f"seed_{holdout_seed}" / "raw"
        predictions = pd.read_parquet(predictions_path(models_dir, holdout_seed, setup))
        predictions = predictions.set_index("user_id")
        data[holdout_seed] = raw_dir, predictions, _sessions_of(raw_dir, predictions["y_true"], setup)
    for holdout_seed, (raw_dir, predictions, sessions) in data.items():
        persona = _persona(raw_dir)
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
        if setup.is_v3:
            first, end = RECENT_WEEKS
            recent = sessions[(sessions["start_time"] >= first) & (sessions["start_time"] < end)]
            results["populations"][str(holdout_seed)]["reference_fewest_sessions"] = (
                score_fewest_sessions(
                    y, recent["user_id"].value_counts(), in_group, frozen["train_churn_rate"],
                    n_resamples,
                )
            )
    if setup.is_v3:
        add_v3_results(results)
    results_path = results_path or results_path_in(models_dir, setup)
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
        if "reference_fewest_sessions" in r:
            reference = {k: round(v["value"], 4) for k, v in r["reference_fewest_sessions"].items()}
            print(f"\nwithout a model, fewest sessions in weeks 7-8: {reference}")
        print(json.dumps(r["group"], indent=2))
    if "auc_band" not in results:
        return
    print(f"\nR2  {results['data_acceptance']}")
    recommended = {p: r["recommended"] for p, r in results["populations"].items()}
    agree = len(set(recommended.values())) == 1
    print(f"R3  recommended: {recommended}{'' if agree else ', the populations disagree: none is picked'}")
    r4 = results["separation"]
    ranges = ", ".join(
        f"{p} {d['mean']:+.4f} [{d['range'][0]:+.4f}, {d['range'][1]:+.4f}]"
        for p, d in r4["populations"].items()
    )
    print(f"R4  {r4['difference']} in {r4['metric']}: {r4['verdict']} ({ranges})")


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------

def log(
    models_dir: Path = MODELS_DIR,
    frozen_path: Path | None = None,
    results_path: Path | None = None,
    setup: Comparison = V2_1,
) -> list[str]:
    """One MLflow run per model and seed, plus one run with the comparison itself."""
    frozen_path = frozen_path or setup.frozen_path
    results_path = results_path or results_path_in(models_dir, setup)
    frozen, results = read_frozen(frozen_path, setup), json.loads(results_path.read_text())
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
        "data_acceptance": results["data_acceptance"],
        "role": "model-comparison",
        "test_data": f"new populations, generator seeds {', '.join(populations)}",
    }
    run_ids = []
    for name in MODELS:
        for i, seed in enumerate(frozen["seeds"]):
            info = frozen["models"][name][str(seed)]
            fitted = {k: v for k, v in info.items() if k not in ("val", "calibration")}
            files = [frozen_path]
            if name in MODEL_SUFFIX:
                files = [model_path(models_dir, name, seed, setup)]
            if name == "lstm":
                files.append(scaler_path(models_dir, setup))
            test = {
                f"test_{s}": {k: v["per_seed"][i] for k, v in r["scores"][name].items()}
                for s, r in populations.items()
            }
            run_ids.append(
                log_run(
                    model_name=f"{setup.prefix}_{name}_seed{seed}",
                    params={**settings[name], **fitted, "random_state": seed},
                    metrics={"val": info["val"], **test},
                    artifacts=files,
                    tags={**tags, "model": name},
                )
            )
    verdicts, reference = {}, {}
    if setup.is_v3:
        verdicts = {
            "auc_band_met": str(results["auc_band"]["met"]),
            "_vs_".join(SEPARATION_PAIR): results["separation"]["verdict"],
        }
        reference = {
            f"test_{s}_fewest_sessions": {
                k: v["value"] for k, v in r["reference_fewest_sessions"].items()
            }
            for s, r in populations.items()
        }
    run_ids.append(
        log_run(
            model_name=setup.prefix,
            params={"seeds": str(frozen["seeds"]), **{k: results[k] for k in ("margin", "n_resamples")}},
            metrics={
                f"test_{s}_mean_{name}": {k: v["mean"] for k, v in r["scores"][name].items()}
                for s, r in populations.items()
                for name in MODELS
            } | reference,
            artifacts=[
                frozen_path,
                results_path,
                *(predictions_path(models_dir, int(s), setup) for s in populations),
            ],
            tags={
                **tags,
                "model": "comparison",
                **{f"best_{s}": r["best"] for s, r in populations.items()},
                **{f"recommended_{s}": r["recommended"] for s, r in populations.items()},
                **verdicts,
            },
        )
    )
    return run_ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the scored models.")
    parser.add_argument("--log", action="store_true", help="log the written results to MLflow")
    add_arguments(parser)
    args = parser.parse_args(argv)
    needed = () if args.log else ("data_dir", "holdout_dir", "holdout_seeds")
    setup = require_arguments(parser, args, *needed)
    paths = output_paths(args.output_dir, setup)
    paths["results_path"] = results_path_in(paths["models_dir"], setup)
    if args.log:
        print(f"{len(log(**paths, setup=setup))} runs logged")
        return
    train_raw_dir, processed_dir = data_dirs(args.data_dir)
    print_report(
        report(
            holdout_dir=args.holdout_dir or HOLDOUT_DIR, holdout_seeds=args.holdout_seeds,
            train_raw_dir=train_raw_dir, processed_dir=processed_dir, setup=setup, **paths,
        )
    )


if __name__ == "__main__":
    main()
