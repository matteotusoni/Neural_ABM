import csv
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from plot_schelling import (  # noqa: E402
    DISPLAY_NAME,
    METRIC_RC,
    MICRO_METRIC_NAMES,
    _fill_micro_metric_entry,
    load_runs,
)
from Schelling.utilities.plots import MODEL_STYLES  # noqa: E402

ABM1_THRESHOLD_COUNT = 3  # run_schelling.py: standard simulations
MODELS = ["Micro", "Micro+Finetune", "Macro-only"]


def rule_stats(micro_dir, griddim, threshold_weighted, alpha, radius, n_runs=None):
    """Compare the ABM1 and ABM2 happiness rules on every (agent, step) of the ABM2 data.

    Neighborhoods follow Agents.jl nearby_ids on a non-periodic grid (Chebyshev metric):
    ABM1 counts same-group agents within radius 1, ABM2 sums 1/d^alpha within `radius`.
    Returns the rule disagreement, the structural misspecification 2 * (1 - AUC) and the
    base-rate gap |P(happy under ABM2) - P(happy under ABM1)|.
    """
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
               if (dy, dx) != (0, 0)]
    # Histograms of the ABM1 count (0..8) split by the ABM2 label, for the AUC.
    count_hist = {True: np.zeros(9), False: np.zeros(9)}
    n_disagree = n_happy1 = n_total = 0
    if n_runs is None:
        n_runs = len(glob.glob(os.path.join(micro_dir, "train_micro_states_*.csv")))
    n_train = int(n_runs * 0.8)
    if n_train == 0:
        raise ValueError(f"No training simulations in {micro_dir}")
    for run in range(n_train):
        path = os.path.join(micro_dir, f"train_micro_states_{run}.csv")
        data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)  # step,node,x_state,node_class,happy
        for step in np.unique(data[:, 0]):
            rows = data[data[:, 0] == step]
            grid = np.zeros(griddim * griddim, dtype=int)
            grid[rows[:, 1]] = rows[:, 3]
            grid = grid.reshape(griddim, griddim)
            for y, x in zip(*np.nonzero(grid)):
                group = grid[y, x]
                count, score = 0, 0.0
                for dy, dx in offsets:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < griddim and 0 <= xx < griddim and grid[yy, xx] == group:
                        score += 1.0 / np.hypot(dx, dy) ** alpha
                        count += max(abs(dy), abs(dx)) <= 1
                happy1, happy2 = count >= ABM1_THRESHOLD_COUNT, score >= threshold_weighted
                count_hist[happy2][count] += 1
                n_disagree += happy1 != happy2
                n_happy1 += happy1
                n_total += 1
    pos, neg = count_hist[True], count_hist[False]
    n_happy2 = pos.sum()
    if n_happy2 == 0 or neg.sum() == 0:
        auc = np.nan  # ABM2 labels are all one class: ranking undefined
    else:
        # P(count_pos > count_neg) + 0.5 * P(tie)
        auc = (pos * (np.cumsum(neg) - neg)).sum() + 0.5 * (pos * neg).sum()
        auc /= n_happy2 * neg.sum()
    return dict(
        disagreement=n_disagree / n_total,
        structural_misspec=2 * (1 - auc),
        base_rate_gap=abs(n_happy2 - n_happy1) / n_total,
        happy_frac_abm2=n_happy2 / n_total,
    )


def mcc(entry):
    """Matthews correlation coefficient from the confusion counts of one metrics entry."""
    tp, fp, fn, tn = (entry[k] for k in ("tp", "fp", "fn", "tn"))
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denom if denom > 0 else 0.0


def mcc_bootstrap_ci(entry, n_boot=2000, level=0.95, seed=0):
    """Percentile CI of the MCC from a multinomial bootstrap of the confusion counts.

    Treats every (agent, step) as independent, so it ignores within-trajectory correlation
    and the interval is optimistic (too narrow).
    """
    counts = np.array([entry[k] for k in ("tp", "fp", "fn", "tn")], dtype=float)
    n = int(counts.sum())
    draws = np.random.default_rng(seed).multinomial(n, counts / n, size=n_boot)
    vals = [mcc(dict(zip(("tp", "fp", "fn", "tn"), d))) for d in draws]
    lo, hi = np.percentile(vals, [50 * (1 - level), 50 * (1 + level)])
    return lo, hi


def run_bootstrap_ci(entries, n_boot=2000, level=0.95, seed=0):
    """Percentile CIs of BSS and MCC from a block bootstrap over eval trajectories.

    `entries` maps model -> metrics entry with a "by_run" list (n, sse, tp, fp, fn, tn per
    trajectory). The same resampled trajectories are used for every model, and the
    baseline move rate m in the BSS is recomputed on each resample.
    Returns {model: {"bss": (lo, hi), "mcc": (lo, hi)}}, or None if by_run is missing.
    """
    if any("by_run" not in e for e in entries.values()):
        return None
    keys = ("n", "sse", "tp", "fp", "fn", "tn")
    tables = {m: np.array([[r[k] for k in keys] for r in e["by_run"]], dtype=float) for m, e in entries.items()}
    n_runs = len(next(iter(tables.values())))
    idx = np.random.default_rng(seed).integers(0, n_runs, size=(n_boot, n_runs))
    out = {}
    for model, table in tables.items():
        sums = table[idx].sum(axis=1)  # (n_boot, len(keys))
        n, sse, tp, fp, fn, tn = sums.T
        m = (tp + fn) / n
        bss = 1.0 - (sse / n) / (m * (1.0 - m))
        mccs = np.array([mcc(dict(tp=a, fp=b, fn=c, tn=d)) for a, b, c, d in zip(tp, fp, fn, tn)])
        q = [50 * (1 - level), 50 * (1 + level)]
        out[model] = {"bss": tuple(np.nanpercentile(bss, q)), "mcc": tuple(np.percentile(mccs, q))}
    return out


def micro_metrics_by_model(metrics):
    out = {}
    for entry in metrics.get("weighted_micro_metrics", []):
        bucket = {name: [] for name in MICRO_METRIC_NAMES}
        _fill_micro_metric_entry(bucket, entry)
        out[entry["model"]] = {name: values[0] for name, values in bucket.items()}
    return out


def collect_rows(args):
    rows = []
    params = {}
    legacy_path = os.path.join(args.results_dir, "ablation_params.csv")
    if os.path.isfile(legacy_path):
        with open(legacy_path) as f:
            params = {int(row["seed"]): row for row in csv.DictReader(f)}
    for name, metrics in load_runs(args.results_dir, "ablation_*").items():
        seed = int(name.rsplit("_", 1)[1])
        run_dir = os.path.join(args.results_dir, name)
        config_path = os.path.join(run_dir, "parameters.json")
        if os.path.isfile(config_path):
            with open(config_path) as f:
                config = json.load(f)
        elif seed in params:
            config = params[seed]
        else:
            raise FileNotFoundError(f"No parameters for {name}: expected {config_path} or an entry in {legacy_path}")
        n_agents = int(config["N_agents"])
        threshold = float(config["threshold_weighted"])
        alpha = float(config["alpha"])
        micro_dir = os.path.join(run_dir, "output", "data_weighted")
        if not os.path.isdir(micro_dir):
            micro_dir = config.get("weighted_micro_dir", micro_dir)
        row = dict(
            seed=seed, N_agents=n_agents, threshold_weighted=threshold, alpha=alpha,
            **rule_stats(micro_dir, args.griddim, threshold, alpha, args.radius, config.get("n_run")),
        )
        by_model = micro_metrics_by_model(metrics)
        entries = {e["model"]: e for e in metrics["weighted_micro_metrics"]}
        move_rate = entries[MODELS[0]]["actual_move_rate"]  # same eval set for all models
        row["happy_frac"] = 1.0 - move_rate
        for model in MODELS:
            row[f"f1_{model}"] = by_model[model]["total_f1"]
            row[f"brier_{model}"] = by_model[model]["brier"]
            row[f"bacc_{model}"] = by_model[model]["balanced_accuracy"]
            row[f"bss_{model}"] = 1.0 - by_model[model]["brier"] / (move_rate * (1.0 - move_rate))
            row[f"mcc_{model}"] = mcc(entries[model])
        cis = run_bootstrap_ci({model: entries[model] for model in MODELS})
        for model in MODELS:
            if cis is not None:  # trajectory block bootstrap (BSS and MCC)
                for key in ("bss", "mcc"):
                    row[f"{key}_lo_{model}"], row[f"{key}_hi_{model}"] = cis[model][key]
            else:  # older runs without by_run: MCC only, (agent, step) treated as independent
                row[f"mcc_lo_{model}"], row[f"mcc_hi_{model}"] = mcc_bootstrap_ci(entries[model])
        rows.append(row)
    return sorted(rows, key=lambda r: r["disagreement"])


SKILL_PANELS = [("bss", r"BSS $\uparrow$"), ("mcc", r"MCC $\uparrow$")]


def _draw_skill_panel(ax, rows, key, ylabel):
    """Per-seed score vs misspecification, with bootstrap CIs and a linear trend per model."""
    x = np.array([r["disagreement"] for r in rows])
    xs = np.linspace(x.min(), x.max(), 100)
    ax.axhline(0, color="0.5", lw=1, zorder=0)
    for model in MODELS:
        style = MODEL_STYLES[model]
        y = np.array([r[f"{key}_{model}"] for r in rows])
        label = DISPLAY_NAME[model]
        if len(x) > 1 and np.ptp(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            ax.plot(xs, slope * xs + intercept, color=style["color"], ls="--", lw=1.5, alpha=0.7)
            if np.ptp(y) > 0:
                label += fr" ($\rho$={spearmanr(x, y).statistic:+.2f})"
        yerr = None
        if f"{key}_lo_{model}" in rows[0]:
            lo = np.array([r[f"{key}_lo_{model}"] for r in rows])
            hi = np.array([r[f"{key}_hi_{model}"] for r in rows])
            yerr = np.clip(np.vstack([y - lo, hi - y]), 0, None)
        ax.errorbar(x, y, yerr=yerr, ls="none", marker=style["marker"], ms=8, color=style["color"],
                    markeredgecolor="white", markeredgewidth=1, elinewidth=1.2, capsize=3,
                    label=label)
    ax.set_xlabel("Misspecification")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", framealpha=0.5)


def _save(fig, outpath):
    fig.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_skill(rows, outpath):
    """Combined BSS + MCC figure at outpath, plus one figure per score (<name>_bss.png, <name>_mcc.png)."""
    root, ext = os.path.splitext(outpath)
    with plt.rc_context(METRIC_RC):
        fig, axes = plt.subplots(1, len(SKILL_PANELS), figsize=(13, 5))
        for ax, (key, ylabel) in zip(axes, SKILL_PANELS):
            _draw_skill_panel(ax, rows, key, ylabel)
        _save(fig, outpath)
        for key, ylabel in SKILL_PANELS:
            fig, ax = plt.subplots(figsize=(6.5, 5))
            _draw_skill_panel(ax, rows, key, ylabel)
            _save(fig, f"{root}_{key}{ext}")


def write_ablation_report(args, outdir):
    rows = collect_rows(args)
    if not rows:
        raise SystemExit(f"No ablation_* runs with metrics.json under {args.results_dir}/")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "misspecification_scores.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_skill(rows, os.path.join(outdir, "misspecification_skill.png"))
    print(f"Saved misspecification_skill[_bss|_mcc].png and misspecification_scores.csv for {len(rows)} seeds in {outdir}")
