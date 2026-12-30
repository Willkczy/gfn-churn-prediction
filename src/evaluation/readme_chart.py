"""The chart in README.md: PR-AUC of the five models on both test populations of `v3`.

  uv run python -m src.evaluation.readme_chart

Reads `models/comparison_v3_results.json`, which `comparison_report --comparison v3` writes. The numbers are
those of the table "PR-AUC" in `docs/model_comparison_v3.md`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.paths import MODELS_DIR, REPO_ROOT

LABELS = {
    "logreg": "Logistic regression",
    "xgb": "XGBoost",
    "xgb_weekly": "XGBoost, weekly values",
    "lstm": "LSTM",
    "ensemble": "Ensemble (XGBoost + LSTM)",
}
# GitHub shows the README on a white or a dark page
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e4e4e4", "mark": "#257de0"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#2b3138", "mark": "#338ced"},
}


def draw(results: dict, theme: dict[str, str], output: Path) -> None:
    populations = results["populations"]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.hashsalt": "gfn", "svg.fonttype": "path"})
    fig, axes = plt.subplots(1, len(populations), figsize=(9.6, 3.5), sharex=True, sharey=True)
    fig.set_facecolor(theme["surface"])
    for ax, (seed, population) in zip(axes, populations.items()):
        for y, model in enumerate(LABELS):
            score = population["scores"][model]["pr_auc"]
            ax.plot(score["range"], [y, y], color=theme["mark"], linewidth=2, solid_capstyle="round", zorder=2)
            ax.plot(score["mean"], y, "o", color=theme["mark"], markersize=10,
                    markeredgecolor=theme["surface"], markeredgewidth=2, zorder=3)
        ax.set_title(f"Test population {seed}", loc="left", fontsize=11, color=theme["ink"])
        ax.set_facecolor(theme["surface"])
        ax.grid(axis="x", color=theme["grid"], linewidth=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=theme["muted"])
        ax.set_xlabel("PR-AUC", color=theme["muted"])
    axes[0].set_yticks(range(len(LABELS)), LABELS.values(), color=theme["ink"])
    axes[0].set_xlim(0.67, 0.74)
    axes[0].set_xticks([0.68, 0.70, 0.72, 0.74])
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=3)
    fig.savefig(output, facecolor=theme["surface"], metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=MODELS_DIR / "comparison_v3_results.json")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "docs" / "images")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    for name, theme in THEMES.items():
        draw(results, theme, args.output_dir / f"pr_auc_v3_{name}.svg")


if __name__ == "__main__":
    main()
