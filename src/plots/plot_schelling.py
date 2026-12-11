import argparse
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from Schelling.models.initialization import build_graph, build_model  # noqa: E402
from Schelling.utilities.data_reader import micro_data_path, read_micro_run  # noqa: E402
from Schelling.utilities.macro import (  # noqa: E402
    macro_loss_feature_indices,
    macro_loss_feature_names,
    predict_macro_dataset,
    read_macro_runs,
)
from Schelling.utilities.plots import (  # noqa: E402
    MODEL_STYLES,
    MODELS,
    collect_eval_stats,
    curve_by_integer_bucket,
    move_calibration_buckets,
)
from Schelling.utilities.utilities import ensure_dir, split_runs  # noqa: E402

# The checkpoint rollouts run tiny graphs; on many-core machines PyTorch's default
# intra-op thread pool makes them ~20x slower than a single thread.
torch.set_num_threads(1)

plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 18,  # same as METRIC_RC, so any new plot matches the others
    "axes.titlesize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
})

# Internal model keys -> names shown on plots and tables.
DISPLAY_NAME = {
    "Micro": "Pre-trained",
    "Micro+Finetune": "M2M",
    "Macro-only": "Macro-only",
    "Data": "Data",
}

MODEL_CHECKPOINTS = {
    "Micro": "rollout_model.pt",
    "Micro+Finetune": "finetuned_model.pt",
    "Macro-only": "macro_only_model.pt",
}

MICRO_METRIC_NAMES = [
    "accuracy",
    "balanced_accuracy",
    "mover_accuracy",
    "tnr",
    "brier",
    "move_precision",
    "move_recall",
    "move_f1",
    "total_f1",
    "bss",
]

# Collected name -> metrics.json key, where they differ.
METRIC_JSON_KEYS = {"tnr": "stayer_accuracy"}

PLOT_METRIC_NAMES = ["total_f1", "tnr", "accuracy", "balanced_accuracy", "brier", "bss"]

# Metrics whose 0 is a meaningful reference (BSS 0 = no better than predicting the observed move rate).
ZERO_LINE_METRICS = {"bss"}

UP, DOWN = r" $\uparrow$", r" $\downarrow$"  # higher / lower is better
PMOVE_LABEL = r"$\mathregular{P_{move}}$"  # upright, same font as the other labels


def macro_mae_label(feature):
    """y label of the macro-MAE plots: move_rate -> "MAE moving rate", move_rate_group_2 -> "MAE moving rate 2"."""
    if feature == "move_rate":
        return "MAE moving rate" + DOWN
    if feature.startswith("move_rate_group_"):
        return f"MAE moving rate {feature.rsplit('_', 1)[-1]}" + DOWN
    return f"MAE ({feature})" + DOWN

METRIC_LABELS = {
    "tnr": "TNR" + UP,
    "mover_accuracy": "TPR (mover recall)" + UP,
    "balanced_accuracy": "Balanced accuracy" + UP,
    "move_precision": "Move precision" + UP,
    "move_recall": "Move recall" + UP,
    "move_f1": "Move F1" + UP,
    "total_f1": "F1" + UP,
    "brier": "Brier" + DOWN,
    "bss": "BSS" + UP,
    "accuracy": "Accuracy" + UP,
}

# Fixed axes height (inches) so figures align when placed side by side;
# don't use tight_layout / bbox_inches="tight" with these.
PANEL_HEIGHT = 4.2
TOP_MARGIN = 0.35
BOTTOM_MARGIN = 0.85
ROW_GAP = 0.6
LEFT_MARGIN = 0.85
RIGHT_MARGIN = 0.25

# Font sizes shared by every figure (axis labels, ticks, legends), so all plots match in the paper.
METRIC_RC = {
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
}
METRIC_LEFT_MARGIN = 1.2
METRIC_PANEL_HEIGHT = 3.0

DATA_STYLE = dict(color="k", linestyle="--")


def _fixed_figsize(width_in, n_rows=1, top_in=TOP_MARGIN, bottom_in=BOTTOM_MARGIN, panel_height=PANEL_HEIGHT):
    height = top_in + n_rows * panel_height + max(n_rows - 1, 0) * ROW_GAP + bottom_in
    return (width_in, height)


def _apply_fixed_margins(
    fig, n_rows=1, top_in=TOP_MARGIN, bottom_in=BOTTOM_MARGIN, left_in=LEFT_MARGIN, right_in=RIGHT_MARGIN,
    panel_height=PANEL_HEIGHT,
):
    """Set absolute-inch margins matching _fixed_figsize()."""
    fig_w, fig_h = fig.get_size_inches()
    kwargs = dict(
        top=1 - top_in / fig_h,
        bottom=bottom_in / fig_h,
        left=left_in / fig_w,
        right=1 - right_in / fig_w,
    )
    if n_rows > 1:
        kwargs["hspace"] = ROW_GAP / panel_height
    fig.subplots_adjust(**kwargs)


def _save_metric_fig(fig, ax, outpath, small):
    """With small=True, save <name>_small.png without x-axis labels (y label keeps METRIC_RC size)."""
    if not small:
        fig.savefig(outpath, dpi=150)
        return
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelbottom=False, length=0)
    if ax.yaxis.label.get_text():
        # Same label size as every other plot; shrink only long labels (e.g. "MAE (move_rate_group_2)") until they fit inside the figure.
        renderer = fig.canvas.get_renderer()
        fig_h = fig.get_size_inches()[1] * fig.dpi

        def overflows():
            box = ax.yaxis.label.get_window_extent(renderer)
            return box.y1 > 0.99 * fig_h or box.y0 < 0.01 * fig_h

        while ax.yaxis.label.get_fontsize() > 10 and overflows():
            ax.yaxis.label.set_fontsize(ax.yaxis.label.get_fontsize() - 1)
    root, ext = os.path.splitext(outpath)
    fig.savefig(f"{root}_small{ext}", dpi=150)


def _glob_pattern_dirs(results_dir, pattern):
    """`pattern` is a comma-separated list of globs, e.g. "schelling*,ablation_*"."""
    matches = set()
    for subpattern in (p.strip() for p in pattern.split(",")):
        if subpattern:
            matches.update(glob.glob(os.path.join(results_dir, subpattern)))
    return sorted(matches)


def load_runs(results_dir, pattern):
    runs = {}
    for run_dir in _glob_pattern_dirs(results_dir, pattern):
        path = os.path.join(run_dir, "metrics.json")
        if os.path.isfile(path):
            with open(path) as f:
                runs[os.path.basename(run_dir)] = json.load(f)
    return runs


# ---------------------------------------------------------------- metrics.json

def collect_ABM1_rollout_by_horizon(runs):
    """horizon -> list of per-run errors."""
    data = {}
    for metrics in runs.values():
        for h, v in metrics.get("micro", {}).get("open_loop_rollout_error_by_horizon", {}).items():
            data.setdefault(int(h), []).append(v)
    return data


def _f1(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _fill_micro_metric_entry(data_bucket, entry):
    for name in MICRO_METRIC_NAMES:
        if name not in ("total_f1", "bss"):
            data_bucket[name].append(entry[METRIC_JSON_KEYS.get(name, name)])
    # bss: Brier skill score vs. always predicting the observed move rate m, 1 - Brier / (m (1 - m)).
    m = entry["actual_move_rate"]
    data_bucket["bss"].append(1.0 - entry["brier"] / (m * (1.0 - m)) if 0 < m < 1 else float("nan"))
    # total_f1: macro-average of move-class and stayer-class F1.
    tn, fn = entry["tn"], entry["fn"]
    stayer_precision = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    stayer_f1 = _f1(stayer_precision, entry["stayer_accuracy"])
    data_bucket["total_f1"].append((entry["move_f1"] + stayer_f1) / 2.0)


def _micro_metric_entries(runs):
    for metrics in runs.values():
        for entry in metrics.get("weighted_micro_metrics", []):
            if entry.get("model") in MODELS:
                yield entry["model"], entry


def collect_micro_metrics(runs):
    data = {model: {name: [] for name in MICRO_METRIC_NAMES} for model in MODELS}
    for model, entry in _micro_metric_entries(runs):
        _fill_micro_metric_entry(data[model], entry)
    return data


def collect_group_metrics(runs):
    data = {model: {} for model in MODELS}
    groups = set()
    for model, entry in _micro_metric_entries(runs):
        for group, gstats in entry.get("by_group", {}).items():
            groups.add(group)
            group_bucket = data[model].setdefault(group, {name: [] for name in MICRO_METRIC_NAMES})
            _fill_micro_metric_entry(group_bucket, gstats)
    return data, sorted(groups, key=int)


def collect_best_loss(runs):
    keys = {
        "Micro": ("micro", "best_one_step_val_loss"),
        "Micro+Finetune": ("macro", "finetune_best_val_loss"),
        "Macro-only": ("macro", "macro_only_best_val_loss"),
    }
    data = {model: [] for model in MODELS}
    for metrics in runs.values():
        for model, (section, key) in keys.items():
            section_metrics = metrics.get(section, {})
            value = section_metrics.get(key, section_metrics.get(key.replace("_val_", "_test_")))
            if value is not None:
                data[model].append(value)
    return data


# ---------------------------------------------------------------- checkpoints

def _iter_eval_runs(args, data_subdir, extra_subdirs=()):
    """Read only the held-out micro trajectories and keep their run IDs."""
    graphs = {}
    for run_dir in _glob_pattern_dirs(args.results_dir, args.pattern):
        data_dir = os.path.join(run_dir, "output", data_subdir)
        required = [os.path.join(run_dir, "models"), data_dir]
        required += [os.path.join(run_dir, "output", sub) for sub in extra_subdirs]
        if not all(os.path.isdir(path) for path in required):
            continue

        config = Path(run_dir) / "parameters.json"
        n_run = None
        if config.is_file():
            with config.open() as handle:
                n_run = json.load(handle).get("n_run")
        if n_run is None:
            n_run = len(glob.glob(os.path.join(data_dir, "train_micro_states_*.csv")))
        if n_run == 0:
            continue
        run_ids = split_runs(np.arange(n_run))[2].tolist()
        eval_set = torch.stack([
            read_micro_run(micro_data_path(data_dir, run_id), args.ngroups, args.device)
            for run_id in run_ids
        ])
        griddim = int(round(eval_set.shape[2] ** 0.5))
        if griddim not in graphs:
            graphs[griddim] = build_graph(griddim, args.radius, args.device)
        edge_index, edge_attr = graphs[griddim]
        yield run_dir, eval_set, edge_index, edge_attr, run_ids


def _iter_models(run_dir, args, labels=MODELS):
    """Yield (label, model) for each saved checkpoint in run_dir/models."""
    for label in labels:
        path = os.path.join(run_dir, "models", MODEL_CHECKPOINTS[label])
        if not os.path.exists(path):
            continue
        model = build_model(args.ngroups, args.hidden_dim, args.device)
        model.load_state_dict(torch.load(path, map_location=args.device))
        model.eval()
        yield label, model


def _add_curve(buckets, curve):
    """Append each non-NaN curve value to buckets[x]."""
    for x, value in enumerate(curve):
        if value == value:  # skip NaN (bucket has no agents)
            buckets.setdefault(x, []).append(float(value))


def collect_macro_results(args):
    """Per-seed macro move-rate predictions on the weighted eval runs.

    Returns (mae, actual_curves, model_curves, feature_order):
      mae[model][feature] -> list of per-seed MAE
      actual_curves[feature][step] -> list of per-seed mean actual value
      model_curves[model][feature][step] -> list of per-seed mean predicted value
    """
    mae = {model: {} for model in MODELS}
    actual_curves = {}
    model_curves = {model: {} for model in MODELS}
    feature_order = []

    for run_dir, eval_micro, edge_index, edge_attr, run_ids in _iter_eval_runs(args, "data_weighted", ["macro_weighted"]):
        macro_dir = os.path.join(run_dir, "output", "macro_weighted")
        if not glob.glob(os.path.join(macro_dir, "train_macro_states_*.csv")):
            continue
        macro_data, feature_names = read_macro_runs(macro_dir, run_ids, args.device)
        loss_features = macro_loss_feature_names(feature_names)
        if not loss_features:
            continue
        eval_targets = macro_data[:, :, macro_loss_feature_indices(feature_names)]

        for name in loss_features:
            if name not in feature_order:
                feature_order.append(name)

        actual_mean = eval_targets.mean(dim=0).cpu().numpy()
        for idx, name in enumerate(loss_features):
            _add_curve(actual_curves.setdefault(name, {}), actual_mean[:, idx])

        for label, model in _iter_models(run_dir, args):
            preds = predict_macro_dataset(model, eval_micro, edge_index, edge_attr, loss_features)
            pred_mean = preds.mean(dim=0).cpu().numpy()
            for idx, name in enumerate(loss_features):
                mae[label].setdefault(name, []).append((preds[:, :, idx] - eval_targets[:, :, idx]).abs().mean().item())
                _add_curve(model_curves[label].setdefault(name, {}), pred_mean[:, idx])

    return mae, actual_curves, model_curves, feature_order


def collect_pmove(args):
    """P(move) vs same-type-neighbor count, data vs each model, per group and overall.

    Returns (group_curves, group_actual, overall_curves, overall_actual):
      group_curves[model][group][count] / overall_curves[model][count] -> list of per-seed mean P(move)
      group_actual[group][count] / overall_actual[count] -> list of per-seed empirical move rate
    """
    group_curves = {model: {} for model in MODELS}
    overall_curves = {model: {} for model in MODELS}
    group_actual, overall_actual = {}, {}

    for run_dir, eval_set, edge_index, edge_attr, _ in _iter_eval_runs(args, "data_weighted"):
        first = True
        for label, model in _iter_models(run_dir, args):
            stats = collect_eval_stats(eval_set, model, edge_index, edge_attr, radius=args.radius, alpha=args.alpha)
            same_count = stats["same_count"]
            if same_count.numel() == 0:
                continue

            masks = [(None, torch.ones_like(same_count, dtype=torch.bool))]
            masks += [(g, stats["group_id"] == g) for g in range(1, args.ngroups + 1)]
            for group, mask in masks:
                if not mask.any():
                    continue
                max_bucket = int(same_count[mask].max().item())
                model_buckets = overall_curves[label] if group is None else group_curves[label].setdefault(group, {})
                _add_curve(model_buckets, curve_by_integer_bucket(same_count[mask], stats["move_prob"][mask], max_bucket))
                if first:
                    actual_buckets = overall_actual if group is None else group_actual.setdefault(group, {})
                    _add_curve(
                        actual_buckets,
                        curve_by_integer_bucket(same_count[mask], stats["actual_moved"][mask], max_bucket),
                    )
            first = False

    return group_curves, group_actual, overall_curves, overall_actual


def collect_ABM1_move_calibration(args):
    """Pre-trained model's P(move) vs data on ABM1 (standard) eval data,
    overall and per group, one mean per seed per bucket."""
    overall_data, overall_model = {}, {}
    group_data, group_model = {}, {}

    def add_seed_means(target, buckets):
        for count, values in buckets.items():
            target.setdefault(count, []).append(sum(values) / len(values))

    for run_dir, eval_set, edge_index, edge_attr, _ in _iter_eval_runs(args, "data_standard"):
        for _, model in _iter_models(run_dir, args, labels=["Micro"]):
            observed, predicted, group_observed, group_predicted = move_calibration_buckets(
                eval_set, model, edge_index, edge_attr
            )
            add_seed_means(overall_data, observed)
            add_seed_means(overall_model, predicted)
            for group, buckets in group_observed.items():
                add_seed_means(group_data.setdefault(group, {}), buckets)
            for group, buckets in group_predicted.items():
                add_seed_means(group_model.setdefault(group, {}), buckets)

    return overall_data, overall_model, group_data, group_model


# ---------------------------------------------------------------- drawing

def _draw_candlestick(ax, position, values, color, width=0.6, hatch=None):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return
    low, high = values.min(), values.max()
    if values.size == 1:
        q1 = q3 = median = values[0]
    else:
        q1, median, q3 = np.percentile(values, [25, 50, 75])

    ax.vlines(position, low, high, color=color, linewidth=1.7, zorder=2)
    body_low, body_high = min(q1, q3), max(q1, q3)
    ax.bar(
        position,
        max(body_high - body_low, 1e-12),
        bottom=body_low,
        width=width,
        color=color,
        alpha=0.55,
        edgecolor=color,
        linewidth=1.7,
        hatch=hatch,
        zorder=3,
    )
    ax.hlines(median, position - width / 2, position + width / 2, color=color, linewidth=2.6, zorder=4)


def _draw_model_candlesticks(ax, values_by_model, ylabel):
    for i, model in enumerate(MODELS):
        _draw_candlestick(ax, i, values_by_model[model], MODEL_STYLES[model]["color"])
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([DISPLAY_NAME[m] for m in MODELS], rotation=15)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)


def _draw_band(ax, buckets, color, label, band_alpha=0.2, **line_kwargs):
    """Mean line with a ±std band over buckets[x] -> list of values."""
    if not buckets:
        return
    xs = sorted(buckets)
    means = np.array([np.mean(buckets[x]) for x in xs])
    stds = np.array([np.std(buckets[x]) for x in xs])
    line_kwargs.setdefault("linestyle", "-")
    ax.plot(xs, means, color=color, label=label, **line_kwargs)
    ax.fill_between(xs, means - stds, means + stds, color=color, alpha=band_alpha, linewidth=0)


def plot_ABM1_rollout_horizon_spread(data, outpath):
    if not data:
        return
    ensure_dir(outpath)
    with plt.rc_context(METRIC_RC):
        fig, ax = plt.subplots(figsize=_fixed_figsize(7))
        _draw_band(
            ax, data, MODEL_STYLES["Micro"]["color"], f"ABM1 {DISPLAY_NAME['Micro']} mean ± std",
            linewidth=2.4, marker="o", zorder=3,
        )
        ax.set_xlabel("Rollout horizon")
        ax.set_ylabel("ABM1 rollout error (state MSE)" + DOWN)
        ax.grid(True, alpha=0.3)
        _apply_fixed_margins(fig, left_in=METRIC_LEFT_MARGIN)
        fig.savefig(outpath, dpi=150)
        plt.close(fig)


def _metric_figure(outpath, width, draw, small, panel_height=METRIC_PANEL_HEIGHT):
    """Shared frame for the per-metric plots; draw(ax) fills the axes."""
    with plt.rc_context(METRIC_RC):
        ensure_dir(outpath)
        fig, ax = plt.subplots(figsize=_fixed_figsize(width, panel_height=panel_height))
        draw(ax)
        _apply_fixed_margins(fig, left_in=METRIC_LEFT_MARGIN, panel_height=panel_height)
        _save_metric_fig(fig, ax, outpath, small)
        plt.close(fig)


def _zero_line(ax, metric):
    if metric in ZERO_LINE_METRICS:
        ax.axhline(0, color="0.5", lw=1, zorder=0)


def plot_micro_metrics_candlesticks(data, outdir, metrics=PLOT_METRIC_NAMES, small=False):
    for metric in metrics:
        _metric_figure(
            os.path.join(outdir, f"micro_metrics_{metric}.png"), 5,
            lambda ax: (
                _draw_model_candlesticks(ax, {m: data[m][metric] for m in MODELS}, METRIC_LABELS.get(metric, metric)),
                _zero_line(ax, metric),
            ),
            small,
        )


def plot_group_metrics_candlesticks(data, groups, outdir, metrics=PLOT_METRIC_NAMES, small=False):
    if not groups:
        return
    n_models = len(MODELS)
    width = 0.8 / n_models

    def draw(ax, metric):
        for gi, group in enumerate(groups):
            for mi, model in enumerate(MODELS):
                values = data[model].get(group, {}).get(metric, [])
                position = gi + (mi - (n_models - 1) / 2) * width
                _draw_candlestick(ax, position, values, MODEL_STYLES[model]["color"], width=width * 0.9)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"Group {g}" for g in groups])
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        ax.grid(True, alpha=0.3)
        _zero_line(ax, metric)

    for metric in metrics:
        _metric_figure(
            os.path.join(outdir, f"group_metrics_{metric}.png"), 1.6 * len(groups) + 2,
            lambda ax: draw(ax, metric), small,
        )


def plot_best_loss_candlesticks(data, outpath):
    _metric_figure(
        outpath, 5.5, lambda ax: _draw_model_candlesticks(ax, data, "Best val loss" + DOWN),
        small=False, panel_height=PANEL_HEIGHT,
    )


def plot_macro_mae_candlesticks(data, features, outdir, small=False):
    for feature in features:
        _metric_figure(
            os.path.join(outdir, f"macro_mae_{feature}.png"), 5,
            lambda ax: _draw_model_candlesticks(
                ax, {m: data[m].get(feature, []) for m in MODELS}, macro_mae_label(feature)
            ),
            small,
        )


def plot_macro_rate_curves(actual_curves, model_curves, features, outdir, small=False):
    def draw(ax, feature):
        _draw_band(ax, actual_curves.get(feature, {}), label=DISPLAY_NAME["Data"],
                   band_alpha=0.15, linewidth=2.6, **DATA_STYLE)
        for model in MODELS:
            _draw_band(ax, model_curves[model].get(feature, {}), MODEL_STYLES[model]["color"],
                       DISPLAY_NAME[model], linewidth=2.8)
        ax.set_xlabel("Step")
        ax.set_ylabel("Moving rate")
        if feature != "move_rate":
            ax.set_title(f"Group {feature.rsplit('_', 1)[-1]}")
        ax.grid(True, alpha=0.3)

    for feature in features:
        if not actual_curves.get(feature) and not any(model_curves[m].get(feature) for m in MODELS):
            continue
        _metric_figure(
            os.path.join(outdir, f"macro_rate_{feature}.png"), 7, lambda ax: draw(ax, feature), small,
        )


def plot_legend(outdir):
    """Standalone legend shared by all figures."""
    outpath = os.path.join(outdir, "legend.png")
    ensure_dir(outpath)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=MODEL_STYLES[model]["color"], alpha=0.55, label=DISPLAY_NAME[model])
        for model in MODELS
    ]
    handles.append(
        plt.Line2D([0], [0], color="k", linestyle="--", marker="s", linewidth=2, label=DISPLAY_NAME["Data"])
    )
    fig, ax = plt.subplots(figsize=(6, 0.8))
    ax.axis("off")
    ax.legend(
        handles=handles,
        loc="center",
        ncol=len(handles),
        frameon=True,
        fontsize=METRIC_RC["legend.fontsize"],
        handlelength=1.5,
        handleheight=1.0,
        columnspacing=2.0,
        handletextpad=0.5,
    )
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)


def _draw_pmove_curves(ax, model_buckets, actual_buckets):
    _draw_band(ax, actual_buckets, label="Data (empirical)", band_alpha=0.15,
               marker="s", markersize=7, linewidth=2.6, **DATA_STYLE)
    for model in MODELS:
        _draw_band(ax, model_buckets.get(model, {}), MODEL_STYLES[model]["color"], DISPLAY_NAME[model],
                   marker="o", markersize=7, linewidth=2.8)
    ax.set_xlabel("Number of same-type neighbors")
    ax.set_ylabel(PMOVE_LABEL)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)


def _pmove_figure(outpath, model_buckets, actual_buckets, title=None, panel_height=PANEL_HEIGHT):
    with plt.rc_context(METRIC_RC):
        ensure_dir(outpath)
        fig, ax = plt.subplots(figsize=_fixed_figsize(7, panel_height=panel_height))
        _draw_pmove_curves(ax, model_buckets, actual_buckets)
        if title:
            ax.set_title(title)
        _apply_fixed_margins(fig, left_in=METRIC_LEFT_MARGIN, panel_height=panel_height)
        fig.savefig(outpath, dpi=150)
        plt.close(fig)


def plot_pmove_distribution_by_group(curves, actual_curves, ngroups, outdir):
    for group in range(1, ngroups + 1):
        model_buckets = {model: curves[model].get(group, {}) for model in MODELS}
        if not actual_curves.get(group) and not any(model_buckets.values()):
            continue
        _pmove_figure(
            os.path.join(outdir, f"pmove_distribution_group{group}.png"),
            model_buckets, actual_curves.get(group, {}), title=f"Group {group}",
        )


def plot_pmove_distribution_overall(curves, actual_curves, outdir, filename="pmove_distribution.png",
                                    panel_height=PANEL_HEIGHT):
    if not actual_curves and not any(curves[model] for model in MODELS):
        return
    _pmove_figure(os.path.join(outdir, filename), curves, actual_curves, panel_height=panel_height)


def plot_ABM1_move_calibration(overall_data, overall_model, group_data, group_model, outdir):
    def draw(data_buckets, model_buckets, outpath):
        with plt.rc_context(METRIC_RC):
            _draw_calibration(data_buckets, model_buckets, outpath)

    def _draw_calibration(data_buckets, model_buckets, outpath):
        ensure_dir(outpath)
        fig, ax = plt.subplots(figsize=_fixed_figsize(7))
        _draw_band(ax, data_buckets, label="Data", band_alpha=0.15, marker="s", linewidth=2, **DATA_STYLE)
        _draw_band(ax, model_buckets, MODEL_STYLES["Micro"]["color"], f"{DISPLAY_NAME['Micro']} mean ± std",
                   marker="o", linewidth=2.2)
        ax.set_xlabel("Same-group neighbors")
        ax.set_ylabel(PMOVE_LABEL)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        _apply_fixed_margins(fig)
        fig.savefig(outpath, dpi=150)
        plt.close(fig)

    if overall_data or overall_model:
        draw(overall_data, overall_model, os.path.join(outdir, "ABM1_move_calibration.png"))

    for group in sorted(set(group_data) | set(group_model)):
        draw(
            group_data.get(group, {}), group_model.get(group, {}),
            os.path.join(outdir, f"ABM1_move_calibration_group{group}.png"),
        )


def add_checkpoint_args(parser):
    """Hyperparameters needed to rebuild checkpoints; must match the runs (defaults: run_schelling_small.sh)."""
    parser.add_argument("--ngroups", default=3, type=int)
    parser.add_argument("--hidden_dim", default=64, type=int)
    parser.add_argument("--radius", default=2, type=int)
    parser.add_argument("--alpha", default=1.0, type=float)
    parser.add_argument("--device", default="cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument(
        "--pattern", default="schelling*,ablation_*",
        help="Comma-separated list of glob patterns (matched under --results_dir) "
             "identifying run directories, e.g. \"schelling*,ablation_*\".",
    )
    parser.add_argument(
        "--outdir", default=None,
        help="Defaults to --results_dir. Plots are saved under <outdir>/plots.",
    )
    parser.add_argument(
        "--small", action="store_true",
        help="Render only the compact <name>_small.png variants of the micro/group-metric, "
             "macro-MAE and macro move-rate plots (no x-axis, larger y-label).",
    )
    parser.add_argument(
        "--skip_pmove_distribution", action="store_true",
        help="Skip the P(move)-vs-same-type-neighbors plots (these reload every run's checkpoints).",
    )
    parser.add_argument(
        "--skip_abm1_move_calibration", action="store_true",
        help="Skip the ABM1 (pre-trained) move-calibration plots (these reload every run's checkpoints).",
    )
    parser.add_argument(
        "--skip_macro_mae", action="store_true",
        help="Skip the macro-quantity MAE plots.",
    )
    parser.add_argument("--ablation", action="store_true", help="Plot rule disagreement and micro skill.")
    parser.add_argument("--griddim", default=16, type=int, help="Grid width for the ablation.")
    add_checkpoint_args(parser)
    args = parser.parse_args()
    outdir = os.path.join(args.outdir or args.results_dir, "plots")

    if args.ablation:
        from Schelling.utilities.ablation_report import write_ablation_report

        write_ablation_report(args, outdir)
        return

    runs = load_runs(args.results_dir, args.pattern)
    if not runs:
        raise SystemExit(f"No metrics.json found under {args.results_dir}/{args.pattern}/")
    print(f"Loaded {len(runs)} run(s): {', '.join(runs)}")

    if not args.small:
        plot_legend(outdir)
        plot_ABM1_rollout_horizon_spread(
            collect_ABM1_rollout_by_horizon(runs), os.path.join(outdir, "ABM1_rollout_error_by_horizon_spread.png")
        )
        plot_best_loss_candlesticks(collect_best_loss(runs), os.path.join(outdir, "best_val_loss.png"))

    plot_micro_metrics_candlesticks(collect_micro_metrics(runs), outdir, small=args.small)
    group_data, groups = collect_group_metrics(runs)
    plot_group_metrics_candlesticks(group_data, groups, outdir, small=args.small)

    if not args.small and not args.skip_pmove_distribution:
        group_curves, group_actual, overall_curves, overall_actual = collect_pmove(args)
        plot_pmove_distribution_by_group(group_curves, group_actual, args.ngroups, outdir)
        plot_pmove_distribution_overall(overall_curves, overall_actual, outdir)
        plot_pmove_distribution_overall(
            overall_curves, overall_actual, outdir,
            filename="pmove_distribution_vertical.png",
            panel_height=PANEL_HEIGHT * 1.5,
        )

    if not args.small and not args.skip_abm1_move_calibration:
        calibration = collect_ABM1_move_calibration(args)
        plot_ABM1_move_calibration(*calibration, outdir)

    mae, actual_rate_curves, model_rate_curves, features = collect_macro_results(args)
    if not features:
        print(f"No models/ + output/data_weighted/ + output/macro_weighted/ under "
              f"{args.results_dir}/{args.pattern}/ -- skipping macro plots.")
    plot_macro_rate_curves(actual_rate_curves, model_rate_curves, features, outdir, small=args.small)
    if not args.skip_macro_mae:
        plot_macro_mae_candlesticks(mae, features, outdir, small=args.small)

    print(f"Saved plots to {outdir}")


if __name__ == "__main__":
    main()
