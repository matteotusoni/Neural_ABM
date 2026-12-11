"""Aggregate results/predator_prey*/metrics.json across seeds and render
candlestick charts (min/max whiskers, Q1-Q3 body, median line) comparing the
three trained models: Pre-trained (Micro), Finetuned (Micro+Finetune) and
Macro-only, on the predator behaviour only (ABM2):
  - weighted_pred_direction_brier.png: pred_move direction Brier score;
  - weighted_pred_hunting_kl.png: hunting KL(ABM || model);
plus the MAE (one-step prediction vs ABM on the eval split) of the two macro
quantities in the table:
  - weighted_macro_prey_count_mae.png: prey count MAE;
  - weighted_macro_prey_eaten_mae.png: prey eaten MAE.

The Brier plot is produced when the input contains that metric.
The collect_* helpers are also reused by table_predatorprey.py.

Usage:
    python3 src/plots/plot_predatorprey.py [--results_dir results] [--pattern "predator_prey*"] [--outdir results]
    (plots are saved under <outdir>/plots, i.e. results/plots by default)
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

# same colors as Predator_Prey/utilities/macro_plots.py
MODEL_STYLES = {
    "Micro": dict(color="blue"),
    "Macro-only": dict(color="red"),
    "Micro+Finetune": dict(color="green"),
}
MODELS = list(MODEL_STYLES)

DISPLAY_NAME = {
    "Micro": "Pre-trained",
    "Micro+Finetune": "Finetuned",
    "Macro-only": "Macro-only",
    "Data": "Data",
}

STAGE_NAMES = ("prey_move", "pred_move")
DIRECTION_METRIC_NAMES = ("top1_acc", "top2_acc", "brier")


def _ensure_dir(outpath):
    folder = os.path.dirname(outpath)
    if folder:
        os.makedirs(folder, exist_ok=True)


def load_runs(results_dir, pattern):
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, pattern, "metrics.json"))):
        run_id = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            runs[run_id] = json.load(f)
    return runs


def collect_weighted_direction_metrics(runs):
    """metrics.json["weighted_direction_metrics"]: {model: {stage: {...}}}, all
    three models on the ABM2 eval data.
    """
    data = {model: {stage: {name: [] for name in DIRECTION_METRIC_NAMES} for stage in STAGE_NAMES} for model in MODELS}
    for metrics in runs.values():
        model_dict = metrics.get("weighted_direction_metrics", {})
        for model, stage_dict in model_dict.items():
            if model not in data:
                continue
            for stage, entry in stage_dict.items():
                if stage not in data[model]:
                    continue
                for name in DIRECTION_METRIC_NAMES:
                    value = entry.get(name)
                    if value is not None and value == value:
                        data[model][stage][name].append(value)
    return data


HUNTING_DISTRIBUTION_METRIC_NAMES = ("kl_model_from_abm", "cross_entropy_model")


def collect_weighted_hunting_distribution(runs):
    """metrics.json["weighted_hunting_distribution"]: {model: {kl_model_from_abm,
    cross_entropy_model, cross_entropy_uniform_baseline, entropy_abm, ...}},
    pred_move only, all three models, scored against the full ABM2 distribution.

    Returns data[model][metric] -> list of per-seed values, plus
    data["_random_baseline"]["cross_entropy_uniform_baseline"] (same for every
    model).
    """
    data = {model: {name: [] for name in HUNTING_DISTRIBUTION_METRIC_NAMES} for model in MODELS}
    data["_random_baseline"] = {"cross_entropy_uniform_baseline": []}
    for metrics in runs.values():
        model_dict = metrics.get("weighted_hunting_distribution", {})
        for model, entry in model_dict.items():
            if model not in data:
                continue
            for name in HUNTING_DISTRIBUTION_METRIC_NAMES:
                value = entry.get(name)
                if value is not None and value == value:
                    data[model][name].append(value)
            baseline = entry.get("cross_entropy_uniform_baseline")
            if baseline is not None and baseline == baseline:
                data["_random_baseline"]["cross_entropy_uniform_baseline"].append(baseline)
    return data


def collect_mae(runs, metrics_key, feature):
    """metrics.json[metrics_key][model][feature] -> list of per-seed MAE
    values (teacher-forced one-step prediction vs ABM on the eval split)."""
    data = {model: [] for model in MODELS}
    for metrics in runs.values():
        for model, entry in metrics.get(metrics_key, {}).items():
            value = entry.get(feature)
            if model in data and value is not None and value == value:
                data[model].append(value)
    return data


# (metrics.json key, feature, y label, file name), same rows as the table
MACRO_MAE_PLOTS = [
    ("weighted_population_counts_mae", "prey_count", "Prey count MAE", "weighted_macro_prey_count_mae.png"),
    ("weighted_event_counts_mae", "prey_eaten", "Prey eaten MAE", "weighted_macro_prey_eaten_mae.png"),
]


def _draw_candlestick(ax, position, values, color, width=0.6, hatch=None):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return
    low, high = values.min(), values.max()
    if values.size == 1:
        q1 = q3 = median = values[0]
    else:
        q1, median, q3 = np.percentile(values, [25, 50, 75])

    ax.vlines(position, low, high, color=color, linewidth=1.3, zorder=2)
    body_low, body_high = min(q1, q3), max(q1, q3)
    ax.bar(
        position,
        max(body_high - body_low, 1e-12),
        bottom=body_low,
        width=width,
        color=color,
        alpha=0.55,
        edgecolor=color,
        linewidth=1.3,
        hatch=hatch,
        zorder=3,
    )
    ax.hlines(median, position - width / 2, position + width / 2, color=color, linewidth=2.0, zorder=4)


def plot_model_candlesticks(values_by_model, ylabel, title, outpath):
    """One candlestick per model (Pre-trained, Finetuned, Macro-only),
    across seeds."""
    _ensure_dir(outpath)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for i, model in enumerate(MODELS):
        _draw_candlestick(ax, i, values_by_model.get(model, []), MODEL_STYLES[model]["color"])
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([DISPLAY_NAME[m] for m in MODELS], rotation=15)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--pattern", default="predator_prey*")
    parser.add_argument("--outdir", default=None, help="Defaults to --results_dir. Plots are saved under <outdir>/plots.")
    args = parser.parse_args()

    outdir = os.path.join(args.outdir or args.results_dir, "plots")
    os.makedirs(outdir, exist_ok=True)

    runs = load_runs(args.results_dir, args.pattern)
    if not runs:
        raise SystemExit(f"No metrics.json found under {args.results_dir}/{args.pattern}/")
    print(f"Loaded {len(runs)} run(s): {', '.join(runs)}")

    # predators only: prey random walk in both ABMs
    weighted_direction = collect_weighted_direction_metrics(runs)
    direction_brier = {m: weighted_direction[m]["pred_move"]["brier"] for m in MODELS}
    if any(direction_brier.values()):
        plot_model_candlesticks(
            direction_brier, "Predator direction Brier score", None,
            os.path.join(outdir, "weighted_pred_direction_brier.png"),
        )

    hunting_distribution = collect_weighted_hunting_distribution(runs)
    plot_model_candlesticks(
        {m: hunting_distribution[m]["kl_model_from_abm"] for m in MODELS},
        "Hunting KL(ABM || model)",
        None,
        os.path.join(outdir, "weighted_pred_hunting_kl.png"),
    )
    for metrics_key, feature, ylabel, filename in MACRO_MAE_PLOTS:
        plot_model_candlesticks(
            collect_mae(runs, metrics_key, feature), ylabel, None, os.path.join(outdir, filename),
        )

    print(f"\nSaved plots under {outdir}/")


if __name__ == "__main__":
    main()
