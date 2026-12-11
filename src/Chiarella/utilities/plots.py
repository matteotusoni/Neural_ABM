"""
Plotting utilities for the Chiarella market rule-learning system.

Plots:
  plot_confusion                    - predicted vs. true action confusion matrix
  plot_action_frequency_comparison  - ABM vs. learned buy/sell/hold frequency
  plot_micro_action_comparison      - ABM vs. finetuned model, per class
  plot_three_way_micro_actions      - ABM vs. MacroOnly/Pretrained/Finetuned, per class
  plot_macro_training_curves        - Finetuned/MacroOnly train+val loss vs epoch, Pretrained as reference line
  plot_three_way_macro_paths        - ABM vs MacroOnly/Pretrained/Finetuned, whole-market price/return/... paths
  plot_three_way_macro_class_series - ABM vs MacroOnly/Pretrained/Finetuned, per-class demand/inventory/wealth
  plot_three_way_return_diagnostics - ABM vs MacroOnly/Pretrained/Finetuned, return distribution + autocorrelation
  plot_score_action_diagnostics     - ABM vs learned-model actions over the decision score, + mismatch rate
  plot_trader_type_accuracy_bars    - per-trader-type accuracy, MacroOnly/Pretrained/Finetuned side by side
  plot_trader_type_recall_bars      - per-trader-type recall by action (sell/hold/buy), same three models
  plot_response_function_comparison - true rule vs. learned MLP response, swept over the signal itself
"""

import os

import numpy as np
import pandas as pd


from ABMs.Chiarella.ChiarellaMarketModel import ACTION_NAMES as ACTION_LABELS, CLASS_NAMES

ACTION_COLORS = ["#d62728", "#7f7f7f", "#1f77b4"]

MODEL_STYLES = {
    "ABM":        {"color": "#2ca02c", "lw": 1.8, "ls": "-",  "alpha": 0.9},
    "MacroOnly":  {"color": "#d62728", "lw": 1.2, "ls": "--", "alpha": 0.75},
    "Pretrained": {"color": "#ff7f0e", "lw": 1.2, "ls": "-.", "alpha": 0.75},
    "Finetuned":  {"color": "#1f77b4", "lw": 1.5, "ls": "-",  "alpha": 0.85},
}


def ensure_dir(outpath: str) -> None:
    folder = os.path.dirname(outpath)
    if folder:
        os.makedirs(folder, exist_ok=True)


def autocorr(x: np.ndarray, lag: int) -> float:
    """Pearson correlation between x[:-lag] and x[lag:]."""
    x = np.asarray(x, dtype=float)
    if len(x) <= lag + 1:
        return np.nan
    x0, x1 = x[:-lag], x[lag:]
    if len(x0) < 2 or np.std(x0) <= 1e-12 or np.std(x1) <= 1e-12:
        return np.nan
    return float(np.corrcoef(x0, x1)[0, 1])


def plot_confusion(confusion: list | np.ndarray, outpath: str, title: str) -> None:
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    arr = np.asarray(confusion, dtype=float)
    arr = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(arr, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), ACTION_LABELS)
    ax.set_yticks(range(3), ACTION_LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_action_frequency_comparison(metrics: dict, outpath: str, title: str) -> None:
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    true_freq = metrics.get("true_action_frequencies", [0, 0, 0])
    pred_freq = metrics.get("predicted_action_frequencies", [0, 0, 0])
    x = np.arange(3)
    width = 0.35
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(x - width / 2, true_freq, width, label="ABM")
    ax.bar(x + width / 2, pred_freq, width, label="Learned")
    ax.set_xticks(x, ACTION_LABELS)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_trader_type_accuracy_bars(metrics_by_model: dict, outpath: str, split_name: str) -> None:
    """
    Grouped bar chart: overall action-classification accuracy per trader type
    (fundamentalist, chartist — noise excluded), one bar per model.

    metrics_by_model : {model_name: evaluate_rule_learner(...) output}
                        model_name in {"Pretrained", "MacroOnly", "Finetuned"}
    """
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    class_names = ["fundamentalist", "chartist"]
    model_names = [m for m in ["Pretrained", "MacroOnly", "Finetuned"] if m in metrics_by_model]

    x = np.arange(len(class_names))
    width = 0.8 / max(len(model_names), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for i, model_name in enumerate(model_names):
        acc = [
            metrics_by_model[model_name].get("class_metrics", {}).get(c, {}).get("accuracy", 0.0)
            for c in class_names
        ]
        offset = (i - (len(model_names) - 1) / 2) * width
        ax.bar(x + offset, acc, width, label=model_name,
               color=MODEL_STYLES.get(model_name, {}).get("color"))
    ax.set_xticks(x, [c.capitalize() for c in class_names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{split_name.capitalize()}: per-trader-type action accuracy (noise excluded)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_trader_type_recall_bars(metrics_by_model: dict, outpath: str, split_name: str) -> None:
    """
    One subplot per trader type (fundamentalist, chartist — noise excluded);
    within each, recall per action (sell/hold/buy), grouped by model.

    metrics_by_model : {model_name: evaluate_rule_learner(...) output}
                        model_name in {"Pretrained", "MacroOnly", "Finetuned"}
    """
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    class_names = ["fundamentalist", "chartist"]
    model_names = [m for m in ["Pretrained", "MacroOnly", "Finetuned"] if m in metrics_by_model]

    fig, axes = plt.subplots(1, len(class_names), figsize=(5.5 * len(class_names), 4.2), sharey=True)
    axes = np.atleast_1d(axes)

    x = np.arange(len(ACTION_LABELS))
    width = 0.8 / max(len(model_names), 1)
    for ax, class_name in zip(axes, class_names):
        for i, model_name in enumerate(model_names):
            cm = metrics_by_model[model_name].get("class_metrics", {}).get(class_name)
            recall = cm["recall"] if cm is not None else [0.0, 0.0, 0.0]
            offset = (i - (len(model_names) - 1) / 2) * width
            ax.bar(x + offset, recall, width, label=model_name,
                   color=MODEL_STYLES.get(model_name, {}).get("color"))
        ax.set_xticks(x, ACTION_LABELS)
        ax.set_ylim(0, 1)
        ax.set_title(class_name.capitalize())
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Recall")
    axes[0].legend()
    fig.suptitle(f"{split_name.capitalize()}: per-trader-type recall by action (noise excluded)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_micro_action_comparison(abm_micro: pd.DataFrame, sim_micro: pd.DataFrame, outdir: str) -> None:
    """Per-class action frequency bar chart: ABM vs finetuned model."""
    import matplotlib.pyplot as plt

    if len(sim_micro) == 0:
        return

    colors_abm = ["#d62728", "#7f7f7f", "#1f77b4"]
    colors_sim = ["#ff9896", "#c7c7c7", "#aec7e8"]

    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(14, 4), sharey=False)
    for ax, cls in zip(axes, CLASS_NAMES):
        abm_cls = abm_micro[abm_micro["trader_class"] == cls]
        sim_cls = sim_micro[sim_micro["trader_class"] == cls]
        if len(abm_cls) == 0 and len(sim_cls) == 0:
            ax.set_title(cls)
            continue

        abm_freq = np.array([(abm_cls["action"] == i).mean() if len(abm_cls) else 0.0 for i in range(3)])
        sim_freq = np.array([(sim_cls["action"] == i).mean() if len(sim_cls) else 0.0 for i in range(3)])

        x = np.arange(3)
        w = 0.35
        ax.bar(x - w / 2, abm_freq, w, label="ABM", color=colors_abm, alpha=0.85)
        ax.bar(x + w / 2, sim_freq, w, label="Model", color=colors_sim, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(ACTION_LABELS)
        ax.set_title(cls.capitalize())
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Action Frequency: ABM vs Finetuned Model", fontsize=12)
    plt.tight_layout()
    outpath = os.path.join(outdir, "micro_action_frequency_comparison.png")
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_three_way_micro_actions(
    abm_micro: pd.DataFrame,
    macroonly_micro: pd.DataFrame,
    pretrained_micro: pd.DataFrame,
    finetuned_micro: pd.DataFrame,
    outpath: str,
    split_name: str = "",
) -> None:
    """
    Per-class action frequency bar chart for all four model variants.
    4 groups of bars per class (ABM, MacroOnly, Pretrained, Finetuned).
    """
    import matplotlib.pyplot as plt

    model_order = [
        ("ABM",        abm_micro),
        ("MacroOnly",  macroonly_micro),
        ("Pretrained", pretrained_micro),
        ("Finetuned",  finetuned_micro),
    ]

    fig, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(16, 5), sharey=False)
    n_models = len(model_order)
    w = 0.18
    x = np.arange(3)

    for ax, cls in zip(axes, CLASS_NAMES):
        for m_idx, (label, df) in enumerate(model_order):
            cls_df = df[df["trader_class"] == cls] if len(df) else pd.DataFrame()
            freq = np.array(
                [(cls_df["action"] == i).mean() if len(cls_df) else 0.0 for i in range(3)]
            )
            offset = (m_idx - (n_models - 1) / 2) * w
            st = MODEL_STYLES[label]
            ax.bar(x + offset, freq, w, label=label,
                   color=st["color"], alpha=0.85, edgecolor="white", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(ACTION_LABELS)
        ax.set_title(cls.capitalize())
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3, axis="y")

    title = f"Action Frequencies — {split_name}" if split_name else "Action Frequencies"
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_macro_training_curves(
    finetune_history: dict,
    macro_only_history: dict,
    pretrained_test_loss: float | None,
    outpath: str,
) -> None:
    """
    Finetuned and MacroOnly macro loss curves (train solid, val dashed), with
    the Pretrained test loss as a horizontal reference line.
    """
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    fig, ax = plt.subplots(figsize=(7, 4.5))

    panels = [("Finetuned", finetune_history), ("MacroOnly", macro_only_history)]
    has_any_curve = False
    for label, history in panels:
        train = history.get("train_loss") if history else None
        val = history.get("val_loss") if history else None
        if not train:
            continue
        has_any_curve = True
        epochs = range(1, len(train) + 1)
        color = MODEL_STYLES[label]["color"]
        ax.plot(epochs, train, color=color, ls="-", lw=1.8, label=f"{label} — train")
        if val:
            ax.plot(epochs, val, color=color, ls="--", lw=1.8, label=f"{label} — val")

    if pretrained_test_loss is not None:
        color = MODEL_STYLES["Pretrained"]["color"]
        ax.axhline(
            pretrained_test_loss, color=color, ls=":", lw=1.8,
            label="Pretrained — test (frozen)",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (total)")
    if has_any_curve:
        ax.set_yscale("log")
    ax.set_title("Macro finetuning: Pretrained vs Finetuned vs MacroOnly")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def _with_segment_step(df: pd.DataFrame) -> pd.DataFrame:
    """Replace absolute 'time' with a per-run 0.. step index so runs align."""
    if len(df) == 0:
        return df.copy()
    ordered = df.sort_values(["run", "time"]).copy()
    ordered["segment_step"] = ordered.groupby("run").cumcount()
    return ordered


def _mean_by_step(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.groupby("segment_step", as_index=False)[col].mean().sort_values("segment_step")


def _quantile_band_by_step(
    df: pd.DataFrame, col: str, lower_q: float = 0.10, upper_q: float = 0.90
) -> pd.DataFrame:
    band = df.groupby("segment_step")[col].quantile([lower_q, upper_q]).unstack()
    band.columns = ["lower", "upper"]
    return band.reset_index().sort_values("segment_step")


def _plot_series_with_band(ax, df: pd.DataFrame, col: str, label: str, style: dict) -> None:
    """Per-run faint traces + mean line + 10-90% band, in a model's fixed color."""
    if len(df) == 0:
        return
    color = style["color"]
    for _, run_df in df.groupby("run"):
        ax.plot(run_df["segment_step"], run_df[col], color=color, alpha=0.10, linewidth=0.8)
    mean = _mean_by_step(df, col)
    band = _quantile_band_by_step(df, col)
    ax.fill_between(band["segment_step"], band["lower"], band["upper"], color=color, alpha=0.15)
    ax.plot(
        mean["segment_step"], mean[col],
        color=color, lw=style["lw"], ls=style["ls"], alpha=1.0, label=label,
    )


def _plot_macro_panels(
    sources: list[tuple[str, pd.DataFrame]],
    panels: list[tuple[str, str]],
    grid: tuple[int, int],
    figsize: tuple[float, float],
    outpath: str,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    sources = [(label, _with_segment_step(df)) for label, df in sources]
    fig, axes = plt.subplots(*grid, figsize=figsize)
    for ax, (col, panel_title) in zip(axes.flatten(), panels):
        for label, df in sources:
            _plot_series_with_band(ax, df, col, label, MODEL_STYLES[label])
        ax.set_title(panel_title)
        ax.set_xlabel("Segment step")
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{title}: mean and 10-90% band across runs", y=0.995)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_three_way_macro_paths(
    abm_macro: pd.DataFrame,
    macroonly_macro: pd.DataFrame,
    pretrained_macro: pd.DataFrame,
    finetuned_macro: pd.DataFrame,
    outpath: str,
    split_name: str = "",
) -> None:
    """
    Whole-market path comparison: price / return / volatility / aggregate
    demand / total volume / mispricing, ABM vs all three diff-sim variants.
    Each series is drawn as per-run traces plus a mean line and 10-90% band
    over the model's runs in this split (steps re-indexed per run so runs of
    different absolute 'time' still overlay).
    """
    panels = [
        ("price", "Price"),
        ("return", "Return"),
        ("volatility", "Volatility"),
        ("aggregate_signed_demand", "Aggregate demand"),
        ("total_volume", "Total volume"),
        ("mispricing", "Mispricing"),
    ]
    sources = [
        ("ABM", abm_macro),
        ("MacroOnly", macroonly_macro),
        ("Pretrained", pretrained_macro),
        ("Finetuned", finetuned_macro),
    ]
    title = f"Macro paths — {split_name}" if split_name else "Macro paths"
    _plot_macro_panels(sources, panels, (3, 2), (13, 10), outpath, title)


def plot_three_way_macro_class_series(
    abm_macro: pd.DataFrame,
    macroonly_macro: pd.DataFrame,
    pretrained_macro: pd.DataFrame,
    finetuned_macro: pd.DataFrame,
    outpath: str,
    split_name: str = "",
) -> None:
    """Per-class demand / inventory / wealth paths, ABM vs all three diff-sim variants."""
    panels = [
        (f"{prefix}_{cls}", f"{cls.capitalize()} {label}")
        for prefix, label in (("demand", "demand"), ("avg_inventory", "inventory"), ("avg_wealth", "wealth"))
        for cls in CLASS_NAMES
    ]
    sources = [
        ("ABM", abm_macro),
        ("MacroOnly", macroonly_macro),
        ("Pretrained", pretrained_macro),
        ("Finetuned", finetuned_macro),
    ]
    title = f"Class-level paths — {split_name}" if split_name else "Class-level paths"
    _plot_macro_panels(sources, panels, (3, 3), (15, 10), outpath, title)


def _run_acf_curves(df: pd.DataFrame, col: str, max_lag: int = 20, transform=None) -> tuple[np.ndarray, list]:
    if len(df) == 0:
        return np.arange(1, 2), []
    max_run_len = int(df.groupby("run").size().max())
    lags = np.arange(1, max(2, min(max_lag + 1, max_run_len)))
    curves = []
    for _, run_df in df.sort_values(["run", "time"]).groupby("run"):
        values = run_df[col].to_numpy(dtype=float)
        if transform is not None:
            values = transform(values)
        curves.append(np.array([autocorr(values, lag) for lag in lags], dtype=float))
    return lags, curves


def plot_three_way_return_diagnostics(
    abm_macro: pd.DataFrame,
    macroonly_macro: pd.DataFrame,
    pretrained_macro: pd.DataFrame,
    finetuned_macro: pd.DataFrame,
    outpath: str,
    split_name: str = "",
) -> None:
    """Return distribution + return/squared-return autocorrelation, all four models."""
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    model_order = [
        ("ABM",        abm_macro),
        ("MacroOnly",  macroonly_macro),
        ("Pretrained", pretrained_macro),
        ("Finetuned",  finetuned_macro),
    ]

    all_returns = np.concatenate(
        [df["return"].to_numpy(dtype=float) for _, df in model_order if len(df)]
    ) if any(len(df) for _, df in model_order) else np.array([])
    if all_returns.size == 0:
        bins = np.linspace(-1.0, 1.0, 19)
    else:
        lo, hi = float(np.nanmin(all_returns)), float(np.nanmax(all_returns))
        if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
            lo, hi = lo - 1e-3, hi + 1e-3
        bins = np.linspace(lo, hi, 19)
    grid = np.linspace(bins[0], bins[-1], 200)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for label, df in model_order:
        if len(df) == 0:
            continue
        color = MODEL_STYLES[label]["color"]
        returns = df["return"].to_numpy(dtype=float)
        axes[0].hist(
            returns, bins=bins, density=True,
            alpha=0.35, label=label, color=color,
        )
        mu, sigma = float(np.nanmean(returns)), float(np.nanstd(returns))
        if sigma > 1e-12:
            gaussian = np.exp(-0.5 * ((grid - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            axes[0].plot(grid, gaussian, color=color, linestyle="--", linewidth=1.5)
        lags, curves = _run_acf_curves(df, "return")
        if curves:
            axes[1].plot(lags, np.nanmean(np.stack(curves), axis=0), color=color, label=label)
        lags2, curves2 = _run_acf_curves(df, "return", transform=lambda v: v ** 2)
        if curves2:
            axes[2].plot(lags2, np.nanmean(np.stack(curves2), axis=0), color=color, label=label)

    axes[0].set_title("Return distribution")
    axes[0].set_xlabel("Return")
    axes[0].set_ylabel("Density")
    axes[1].set_title("Return autocorrelation")
    axes[1].set_xlabel("Lag")
    axes[2].set_title("Squared-return autocorrelation")
    axes[2].set_xlabel("Lag")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    title = f"Return diagnostics — {split_name}" if split_name else "Return diagnostics"
    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def _stacked_action_hist(ax, score: np.ndarray, action: np.ndarray, bins: np.ndarray) -> None:
    bottom = np.zeros(len(bins) - 1)
    width = bins[1] - bins[0]
    centers = bins[:-1] + width / 2
    for action_id, (label, color) in enumerate(zip(ACTION_LABELS, ACTION_COLORS)):
        counts, _ = np.histogram(score[action == action_id], bins=bins)
        ax.bar(
            centers, counts, width=width * 0.95, bottom=bottom,
            color=color, label=label, edgecolor="white", linewidth=0.3,
        )
        bottom += counts


def plot_score_action_diagnostics(
    score: np.ndarray,
    true_action: np.ndarray,
    pred_action: np.ndarray,
    outpath: str,
    title: str,
    true_thresholds: tuple[float, float] | None = None,
    n_bins: int = 40,
    x_label: str = "ABM decision score",
    threshold_scale: float | None = None,
) -> None:
    """
    Sell/hold/buy decisions against the ABM decision score.

    Left panel   : ABM (true) actions, stacked histogram over score.
    Middle panel : learned-model actions over the same score axis.
    Right panel  : mismatch rate (pred != true) per score bin.

    The ABM thresholds are drawn as dashed lines. If `threshold_scale` is
    given, score and thresholds are divided by it (normally |buy threshold|),
    so that ABMs whose scores live on different scales can be compared.
    """
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    score = np.asarray(score, dtype=float)
    true_action = np.asarray(true_action, dtype=int)
    pred_action = np.asarray(pred_action, dtype=int)

    if threshold_scale:
        score = score / threshold_scale
        if true_thresholds is not None:
            true_thresholds = tuple(
                t / threshold_scale if t is not None else None for t in true_thresholds
            )
        x_label = f"{x_label} / ABM threshold"

    finite = np.isfinite(score)
    score, true_action, pred_action = score[finite], true_action[finite], pred_action[finite]
    if score.size == 0:
        return

    lo, hi = float(np.min(score)), float(np.max(score))
    if np.isclose(lo, hi):
        lo, hi = lo - 1e-3, hi + 1e-3
    bins = np.linspace(lo, hi, n_bins + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    _stacked_action_hist(axes[0], score, true_action, bins)
    axes[0].set_title("ABM (true) actions")
    axes[0].set_ylabel("Count")

    _stacked_action_hist(axes[1], score, pred_action, bins)
    axes[1].set_title("Learned-model actions")

    mismatch = (true_action != pred_action).astype(float)
    bin_idx = np.clip(np.digitize(score, bins) - 1, 0, n_bins - 1)
    width = bins[1] - bins[0]
    centers = bins[:-1] + width / 2
    error_rate = np.full(n_bins, np.nan)
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.any():
            error_rate[b] = mismatch[mask].mean()
    axes[2].bar(centers, error_rate, width=width * 0.95, color="#9467bd", edgecolor="white", linewidth=0.3)
    axes[2].set_title("Mismatch rate (learned ≠ ABM)")
    axes[2].set_ylabel("Fraction misclassified")
    axes[2].set_ylim(0, 1)

    for i, ax in enumerate(axes):
        ax.set_xlabel(x_label)
        ax.grid(True, alpha=0.3, axis="y")
        if true_thresholds is not None:
            for thr in true_thresholds:
                if thr is not None:
                    ax.axvline(thr, color="black", ls="--", lw=1.2, alpha=0.8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ACTION_COLORS]
    handles += [
        plt.Line2D([0], [0], color="black", ls="--", lw=1.2, label="ABM threshold"),
    ]
    fig.legend(
        handles, ACTION_LABELS + ["ABM threshold"],
        loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, fontsize=9,
    )
    fig.suptitle(title, y=1.14)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()


def plot_response_function_comparison(
    signal: np.ndarray,
    true_probs: np.ndarray,
    model_probs: dict[str, np.ndarray],
    outpath: str,
    title: str,
    x_label: str,
    true_thresholds: tuple[float, float] | None = None,
) -> None:
    """
    Ground-truth rule vs. each model's learned response on a synthetic sweep
    of one signal (log_mispricing for fundamentalist, trend for chartist).
    One subplot per action; the true rule is the black dashed step.

    signal      : [K] swept raw signal values.
    true_probs  : [K, 3] deterministic true-rule probabilities (one-hot).
    model_probs : {model_name: [K, 3]} learned probabilities, model_name a
                  key of MODEL_STYLES (Pretrained / Finetuned / MacroOnly).
    """
    import matplotlib.pyplot as plt

    ensure_dir(outpath)
    signal = np.asarray(signal, dtype=float)
    true_probs = np.asarray(true_probs, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    for action_id, (ax, label) in enumerate(zip(axes, ACTION_LABELS)):
        ax.plot(signal, true_probs[:, action_id], color="black", ls="--", lw=1.6, label="True rule")
        for model_name, probs in model_probs.items():
            probs = np.asarray(probs, dtype=float)
            style = MODEL_STYLES.get(model_name, {"color": None, "lw": 1.4, "ls": "-", "alpha": 0.9})
            ax.plot(
                signal, probs[:, action_id],
                color=style["color"], lw=style["lw"], ls=style["ls"], alpha=style["alpha"],
                label=model_name,
            )
        if true_thresholds is not None:
            for thr in true_thresholds:
                if thr is not None:
                    ax.axvline(thr, color="gray", ls=":", lw=1.0, alpha=0.7)
        ax.set_title(f"P({label})")
        ax.set_xlabel(x_label)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Probability")
    axes[0].legend(fontsize=8)
    fig.suptitle(title, y=1.03)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()
