import csv
import os

import matplotlib.pyplot as plt
import torch

from Schelling.models.graph import build_weighted_edges
from Schelling.models.state import group_id_from_state, infer_actions, neighbor_counts, schelling_neighbors
from Schelling.utilities.utilities import ensure_dir


# Same color/linestyle/marker per model in every plot.
MODEL_STYLES = {
    "Micro": dict(color="blue", linestyle="-", marker="o"),
    "Macro-only": dict(color="red", linestyle="-.", marker="^"),
    "Micro+Finetune": dict(color="green", linestyle="--", marker="s"),
}
# Models in the main-paper plots and tables.
MODELS = ["Micro", "Macro-only", "Micro+Finetune"]


def _style_for(label):
    return MODEL_STYLES.get(label, dict(color=None, linestyle="-", marker="o"))


def move_probability(model, x_t, edge_index, edge_attr):
    logits = model(x_t, edge_index, edge_attr)
    return torch.sigmoid(logits.squeeze(-1))


def _mean(values):
    return sum(values) / len(values)


def _plot_loss_curve(epochs, train_values, val_values, title, ylabel, outpath):
    ensure_dir(outpath)
    plt.figure(figsize=(6, 4.5))
    plt.plot(epochs, train_values, label="train")
    plt.plot(epochs, val_values, label="val")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_one_step_training(history, outdir):
    os.makedirs(outdir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    panels = [
        ("loss", "ABM1 total loss", "total_loss"),
        ("state_loss", "ABM1 state reconstruction", "state_reconstruction"),
        ("move_loss", "ABM1 move supervision", "move_supervision"),
        ("capacity_loss", "ABM1 capacity penalty", "capacity_penalty"),
        ("mass_loss", "ABM1 occupancy conservation", "occupancy_conservation"),
        ("group_mass_loss", "ABM1 group conservation", "group_conservation"),
    ]

    for key, title, slug in panels:
        _plot_loss_curve(
            epochs,
            history[f"train_{key}"],
            history[f"val_{key}"],
            title,
            "Loss",
            os.path.join(outdir, f"ABM1_one_step_training_{slug}.png"),
        )


def move_calibration_buckets(eval_set, model, edge_index, edge_attr):
    """Observed vs predicted P(move) per same-group-neighbor count, one mean per step.

    Returns (observed, predicted, group_observed, group_predicted):
      observed[count] -> list, group_observed[group][count] -> list.
    """
    model.eval()
    count_edges = schelling_neighbors(eval_set.shape[2], eval_set.device)
    observed, predicted = {}, {}
    group_observed, group_predicted = {}, {}

    with torch.no_grad():
        for run_idx in range(eval_set.shape[0]):
            for time_idx in range(eval_set.shape[1] - 1):
                x_t = eval_set[run_idx, time_idx]
                x_tp1 = eval_set[run_idx, time_idx + 1]

                occupied = x_t[:, 0] > 0.5
                same_count = neighbor_counts(x_t, count_edges)[0].long()
                moved = infer_actions(x_t, x_tp1).float()
                pmove = move_probability(model, x_t, edge_index, edge_attr)
                group_id = group_id_from_state(x_t)

                for count in torch.unique(same_count[occupied]).tolist():
                    mask = occupied & (same_count == count)
                    observed.setdefault(count, []).append(moved[mask].mean().item())
                    predicted.setdefault(count, []).append(pmove[mask].mean().item())

                for group in torch.unique(group_id[occupied]).tolist():
                    group_mask = occupied & (group_id == group)
                    for count in torch.unique(same_count[group_mask]).tolist():
                        mask = group_mask & (same_count == count)
                        group_observed.setdefault(group, {}).setdefault(count, []).append(
                            moved[mask].mean().item()
                        )
                        group_predicted.setdefault(group, {}).setdefault(count, []).append(
                            pmove[mask].mean().item()
                        )

    return observed, predicted, group_observed, group_predicted


def _plot_calibration(observed, predicted, title, outpath):
    xs = sorted(set(observed) | set(predicted))
    data_curve = [_mean(observed[x]) if x in observed else float("nan") for x in xs]
    pred_curve = [_mean(predicted[x]) if x in predicted else float("nan") for x in xs]

    ensure_dir(outpath)
    plt.figure(figsize=(7, 5))
    plt.plot(xs, data_curve, marker="o", linestyle="--", label="Data")
    plt.plot(xs, pred_curve, marker="o", label="Model")
    plt.xlabel("Same-group neighbors")
    plt.ylabel(r"$\mathregular{P_{move}}$")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_move_calibration(eval_set, model, edge_index, edge_attr, outdir):
    """Total calibration plot plus one plot per group."""
    observed, predicted, group_observed, group_predicted = move_calibration_buckets(
        eval_set, model, edge_index, edge_attr
    )
    _plot_calibration(
        observed, predicted,
        "ABM1 move probability calibration (total)",
        os.path.join(outdir, "ABM1_move_calibration.png"),
    )
    for group in sorted(set(group_observed) | set(group_predicted)):
        _plot_calibration(
            group_observed.get(group, {}), group_predicted.get(group, {}),
            f"ABM1 move probability calibration — Group {group}",
            os.path.join(outdir, f"ABM1_move_calibration_group{group}.png"),
        )


def plot_rollout_horizon_errors(errors_by_horizon, outpath):
    ensure_dir(outpath)
    horizons = sorted(errors_by_horizon)
    errors = [errors_by_horizon[h] for h in horizons]

    plt.figure(figsize=(6, 4))
    plt.plot(horizons, errors, marker="o")
    plt.xlabel("Rollout horizon")
    plt.ylabel("State MSE")
    plt.title("ABM1 (Pre-trained) — open-loop rollout error")
    plt.grid(True, alpha=0.3)
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_rollout_horizon_comparison(errors_by_label, outpath):
    ensure_dir(outpath)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    labels = list(errors_by_label)
    n_labels = len(labels)

    for idx, label in enumerate(labels):
        errors = errors_by_label[label]
        horizons = sorted(errors)
        values = [errors[h] for h in horizons]
        style = _style_for(label)
        ax.plot(
            horizons,
            values,
            linewidth=2.2,
            markersize=7,
            markeredgewidth=1.2,
            markeredgecolor="white",
            zorder=3 + idx,
            label=label,
            **style,
        )
        # Label each curve's final value, since curves often overlap.
        last_h, last_v = horizons[-1], values[-1]
        ax.annotate(
            f"{label}: {last_v:.4g}",
            xy=(last_h, last_v),
            xytext=(10, (idx - (n_labels - 1) / 2) * 16),
            textcoords="offset points",
            fontsize=8,
            color=style["color"],
            va="center",
        )

    ax.set_xlabel("Rollout horizon")
    ax.set_ylabel("State MSE")
    ax.set_title("Weighted eval rollout error by horizon")
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.18)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


STAT_KEYS = ["same_count", "diff_count", "frac_same", "frac_diff", "weighted_same", "move_prob", "actual_moved", "group_id", "run_id"]


def collect_eval_stats(eval_set, model, edge_index, edge_attr, radius, alpha):
    """Per-agent neighborhood stats, model P(move) and actual moves over all eval steps.

    Neighbor counts use the radius-1 Schelling neighborhood; weighted_same uses
    the weighted ABM's radius/alpha kernel.
    """
    model.eval()
    n_nodes = eval_set.shape[2]
    count_edges = schelling_neighbors(n_nodes, eval_set.device)
    weighted_edge_index, edge_weights = build_weighted_edges(
        int(round(n_nodes ** 0.5)), radius, alpha, device=eval_set.device
    )

    records = {key: [] for key in STAT_KEYS}

    with torch.no_grad():
        for run_idx in range(eval_set.shape[0]):
            for time_idx in range(eval_set.shape[1] - 1):
                x_t = eval_set[run_idx, time_idx]
                x_tp1 = eval_set[run_idx, time_idx + 1]
                occupied = x_t[:, 0] > 0.5
                if not occupied.any():
                    continue

                same_count, diff_count, occ_count = neighbor_counts(x_t, count_edges)
                weighted_same = neighbor_counts(x_t, weighted_edge_index, edge_weights)[0]

                frac_same = torch.zeros_like(same_count)
                frac_diff = torch.zeros_like(diff_count)
                valid_fraction = occupied & (occ_count > 0)
                frac_same[valid_fraction] = same_count[valid_fraction] / occ_count[valid_fraction]
                frac_diff[valid_fraction] = diff_count[valid_fraction] / occ_count[valid_fraction]

                step_values = {
                    "same_count": same_count.long(),
                    "diff_count": diff_count.long(),
                    "frac_same": frac_same,
                    "frac_diff": frac_diff,
                    "weighted_same": weighted_same,
                    "move_prob": move_probability(model, x_t, edge_index, edge_attr),
                    "actual_moved": infer_actions(x_t, x_tp1).float(),
                    "group_id": group_id_from_state(x_t),
                    "run_id": torch.full_like(same_count, run_idx).long(),
                }
                for key, values in step_values.items():
                    records[key].append(values[occupied].cpu())

    long_keys = {"same_count", "diff_count", "group_id", "run_id"}
    return {
        key: torch.cat(items) if items else torch.empty(0, dtype=torch.long if key in long_keys else torch.float32)
        for key, items in records.items()
    }


def curve_by_integer_bucket(x_values, y_values, max_bucket):
    curve = []
    for bucket in range(max_bucket + 1):
        mask = x_values == bucket
        curve.append(y_values[mask].mean().item() if mask.any() else float("nan"))
    return curve


def _curve_by_float_bucket(x_values, y_values, bins):
    bucket = torch.bucketize(x_values, bins, right=True) - 1
    bucket = torch.clamp(bucket, 0, len(bins) - 2)

    curve = []
    for idx in range(len(bins) - 1):
        mask = bucket == idx
        curve.append(y_values[mask].mean().item() if mask.any() else float("nan"))
    return curve


def _plot_group_comparison(
    actual_stats, stats_by_label, key, xlabel, title, outdir, basename, n_bins=None, threshold=None,
):
    """One P(move)-vs-`key` plot per group. n_bins=None buckets by integer value."""
    group_count = int(actual_stats["group_id"].max().item()) if actual_stats["group_id"].numel() else 0
    values = actual_stats[key]

    if n_bins is None:
        max_bucket = int(values.max().item()) if values.numel() else 0
        xs = list(range(max_bucket + 1))

        def curve(x, y):
            return curve_by_integer_bucket(x, y, max_bucket)
    else:
        lo = float(values.min().item()) if values.numel() else 0.0
        hi = float(values.max().item()) if values.numel() else 1.0
        if hi <= lo:
            hi = lo + 1e-6
        bins = torch.linspace(lo, hi, n_bins + 1)
        xs = ((bins[:-1] + bins[1:]) / 2.0).tolist()

        def curve(x, y):
            return _curve_by_float_bucket(x, y, bins)

    os.makedirs(outdir, exist_ok=True)
    for group in range(1, max(group_count, 1) + 1):
        fig, ax = plt.subplots(figsize=(6, 5))
        group_mask = actual_stats["group_id"] == group
        actual_curve = curve(actual_stats[key][group_mask], actual_stats["actual_moved"][group_mask])
        ax.plot(xs, actual_curve, "k--", marker="s", linewidth=2, label="Weighted data")

        for label, stats in stats_by_label.items():
            stats_mask = stats["group_id"] == group
            ax.plot(xs, curve(stats[key][stats_mask], stats["move_prob"][stats_mask]), label=label, **_style_for(label))

        if threshold is not None:
            ax.axvline(threshold, color="red", linestyle=":", linewidth=1.5, label=f"threshold={threshold}")

        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\mathregular{P_{move}}$")
        ax.set_title(f"{title} — Group {group}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"{basename}_group{group}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


def _binary_classification_metrics(prob, truth):
    pred = (prob >= 0.5).float()
    pred_move = pred > 0.5
    true_move = truth > 0.5

    tp = (pred_move & true_move).float().sum().item()
    fp = (pred_move & (~true_move)).float().sum().item()
    fn = ((~pred_move) & true_move).float().sum().item()
    tn = ((~pred_move) & (~true_move)).float().sum().item()

    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    # Most agents stay most steps, so plain accuracy is dominated by stayers;
    # balanced_accuracy averages the mover and stayer accuracies.
    mover_accuracy = recall
    stayer_accuracy = tn / max(tn + fp, 1.0)
    balanced_accuracy = (mover_accuracy + stayer_accuracy) / 2.0

    return {
        "n": int(truth.numel()),
        "accuracy": (pred == truth).float().mean().item() if truth.numel() else float("nan"),
        "balanced_accuracy": balanced_accuracy,
        "mover_accuracy": mover_accuracy,
        "stayer_accuracy": stayer_accuracy,
        "brier": ((prob - truth) ** 2).mean().item() if truth.numel() else float("nan"),
        "move_precision": precision,
        "move_recall": recall,
        "move_f1": f1,
        "actual_move_rate": true_move.float().mean().item() if truth.numel() else float("nan"),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


CSV_FIELDS = [
    "model", "n", "accuracy", "balanced_accuracy", "mover_accuracy", "stayer_accuracy", "brier",
    "move_precision", "move_recall", "move_f1", "actual_move_rate", "tp", "fp", "fn", "tn",
]

# (metrics key, bar label); "brier" is drawn as 1 - Brier.
BAR_METRICS = [
    ("accuracy", "Accuracy (all agents)"),
    ("balanced_accuracy", "Balanced accuracy"),
    ("mover_accuracy", "Accuracy (movers only)"),
    ("stayer_accuracy", "Accuracy (stayers only)"),
    ("move_precision", "Move precision"),
    ("move_recall", "Move recall"),
    ("brier", "1 - Brier"),
]


def _write_micro_metrics(stats_by_label, outpath):
    rows = []
    for label, stats in stats_by_label.items():
        overall = _binary_classification_metrics(stats["move_prob"], stats["actual_moved"])
        overall["model"] = label

        group_id = stats["group_id"]
        overall["by_group"] = {
            str(group): _binary_classification_metrics(
                stats["move_prob"][group_id == group], stats["actual_moved"][group_id == group]
            )
            for group in sorted(set(group_id.tolist()))
        }

        # Sufficient statistics per eval trajectory, for a block bootstrap over trajectories.
        run_id = stats["run_id"]
        by_run = []
        for run in sorted(set(run_id.tolist())):
            mask = run_id == run
            run_metrics = _binary_classification_metrics(stats["move_prob"][mask], stats["actual_moved"][mask])
            by_run.append({
                "run": run,
                "n": run_metrics["n"],
                "sse": ((stats["move_prob"][mask] - stats["actual_moved"][mask]) ** 2).sum().item(),
                **{k: run_metrics[k] for k in ("tp", "fp", "fn", "tn")},
            })
        overall["by_run"] = by_run

        moved_mask = stats["actual_moved"] > 0.5
        overall["weighted_same_score"] = {
            "movers_mean": stats["weighted_same"][moved_mask].mean().item() if moved_mask.any() else float("nan"),
            "stayers_mean": stats["weighted_same"][~moved_mask].mean().item() if (~moved_mask).any() else float("nan"),
        }

        rows.append(overall)

    ensure_dir(outpath)
    with open(outpath, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    x = list(range(len(rows)))
    width = 0.13
    plt.figure(figsize=(11, 5))
    for offset, (key, bar_label) in enumerate(BAR_METRICS, start=-3):
        values = [1.0 - row[key] if key == "brier" else row[key] for row in rows]
        plt.bar([idx + offset * width for idx in x], values, width=width, label=bar_label)
    plt.xticks(x, [row["model"] for row in rows])
    plt.ylim(0.0, 1.0)
    plt.ylabel("Score")
    plt.title("Weighted micro evaluation metrics")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath.replace(".csv", ".png"), dpi=150, bbox_inches="tight")
    plt.close()

    return rows


def plot_weighted_model_comparison(
    eval_set,
    models_by_label,
    edge_index,
    edge_attr,
    radius,
    alpha,
    threshold_weighted,
    outdir,
):
    os.makedirs(outdir, exist_ok=True)

    stats_by_label = {
        label: collect_eval_stats(eval_set, model, edge_index, edge_attr, radius=radius, alpha=alpha)
        for label, model in models_by_label.items()
    }
    actual_stats = next(iter(stats_by_label.values()))

    comparisons = [
        ("same_count", "Number of same-type neighbors", "same-type neighbors",
         "pmove_vs_same_neighbors", None, None),
        ("diff_count", "Number of different-type neighbors", "different-type neighbors",
         "pmove_vs_diff_neighbors", None, None),
        ("frac_same", "Fraction of same-type neighbors", "fraction same-type neighbors",
         "pmove_vs_fraction_same_neighbors", 8, None),
        ("frac_diff", "Fraction of different-type neighbors", "fraction different-type neighbors",
         "pmove_vs_fraction_diff_neighbors", 8, None),
        ("weighted_same", "Weighted same-neighbor score", "weighted same-neighbor score",
         "pmove_vs_weighted_same_score", 12, threshold_weighted),
    ]
    for key, xlabel, what, basename, n_bins, threshold in comparisons:
        _plot_group_comparison(
            actual_stats=actual_stats,
            stats_by_label=stats_by_label,
            key=key,
            xlabel=xlabel,
            title=rf"Weighted micro comparison: $\mathregular{{P_{{move}}}}$ vs {what}",
            outdir=outdir,
            basename=basename,
            n_bins=n_bins,
            threshold=threshold,
        )

    return _write_micro_metrics(stats_by_label, os.path.join(outdir, "weighted_micro_metrics.csv"))
