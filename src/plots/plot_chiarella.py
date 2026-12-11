import argparse
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ABMs.Chiarella.ChiarellaMarketModel import ACTION_NAMES as ACTION_LABELS, CLASS_NAMES  # noqa: E402
from Chiarella.utilities.data_reader import read_market_panel, split_by_time  # noqa: E402
from Chiarella.utilities.plots import autocorr, ensure_dir  # noqa: E402

MODEL_STYLES = {
    "Pretrained": dict(color="#0000FF"),
    "MacroOnly": dict(color="#FF0000"),
    "Finetuned": dict(color="#008000"),
}
MODELS = list(MODEL_STYLES)
UP, DOWN = r" $\uparrow$", r" $\downarrow$"  # higher / lower is better
MODEL_LABELS = {
    "Pretrained": "Pre-trained",
    "MacroOnly": "Macro-only",
    "Finetuned": "M2M",
}
RESTARTED_METRIC_LABELS = {
    "price_mae_pct": "Price MAE (%)" + DOWN,
    "price_mae_h1_pct": "Price MAE h=1 (%)" + DOWN,
    "return_mae_pct": "Return MAE (%)" + DOWN,
    "volatility_mae_pct": "Volatility MAE (%)" + DOWN,
    "mispricing_mae_pct": "Mispricing MAE (%)" + DOWN,
    "aggregate_signed_demand_mae_pct": "Demand MAE (%)" + DOWN,
    "total_volume_mae_pct": "Volume MAE (%)" + DOWN,
}

SPLITS = ["test"]
SUMMARY_METRICS = [
    "loss_loss_price",
    "price_mae",
    "return_mae",
    "volatility_mae",
    "mispricing_mae",
    "aggregate_signed_demand_mae",
    "total_volume_mae",
]
METRIC_LABELS = {
    "aggregate_signed_demand_mae": "Demand MAE" + DOWN,
    "price_mae": "Price MAE" + DOWN,
    "return_mae": "Return MAE" + DOWN,
    "total_volume_mae": "Volume MAE" + DOWN,
    "volatility_mae": "Volatility MAE" + DOWN,
    "loss_loss_price": "Price loss" + DOWN,
    "mispricing_mae": "Mispricing MAE" + DOWN,
}
RULE_PARAMS = {
    "fundamentalist": ["theta_buy", "theta_sell"],
    "chartist": ["theta_buy", "theta_sell"],
    "noise": ["p_buy", "p_sell"],
}
CLOSED_LOOP_METRICS = ["price_mae"]
TRADER_CLASSES = ["fundamentalist", "chartist"]
JOINT_ACTION_LABELS = [f"{fund}/{chart}" for fund in ACTION_LABELS for chart in ACTION_LABELS]
MICRO_METRICS_FILENAME = {"test": "micro_rule_metrics.json", "validation": "micro_rule_metrics_validation.json"}


def _plain(label):
    """Label without the trailing better-direction arrow (for titles)."""
    return label.replace(UP, "").replace(DOWN, "")


def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _load_csv(path):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def load_runs(results_dir, pattern):
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, pattern))):
        if not os.path.isdir(path):
            continue
        metrics_dir = os.path.join(path, "metrics")
        summary = _load_json(os.path.join(metrics_dir, "results_summary.json"))
        if summary is None:
            continue
        run_id = os.path.basename(path)
        runs[run_id] = {
            "run_dir": path,
            "results_summary": summary,
            "finetuning_history": _load_json(os.path.join(metrics_dir, "finetuning_history.json")),
            "finetuning_history_macroonly": _load_json(
                os.path.join(metrics_dir, "finetuning_history_macroonly.json")
            ),
            "micro_rule_metrics": {
                split: _load_json(os.path.join(metrics_dir, filename))
                for split, filename in MICRO_METRICS_FILENAME.items()
            },
            "closed_loop_summary": _load_json(os.path.join(metrics_dir, "closed_loop_summary.json")),
            "trader_type_action_metrics": _load_csv(os.path.join(metrics_dir, "trader_type_action_metrics.csv")),
            "parameters": _load_csv(os.path.join(metrics_dir, "parameters.csv")),
        }
    return runs


def _split_kwargs(run):
    """train_frac / val_frac / drop_initial_steps the run was launched with."""
    params = run.get("parameters")
    if params is None:
        return {}
    values = dict(zip(params["parameter"], params["value"]))
    kwargs = {}
    for key, cast in (("train_frac", float), ("val_frac", float), ("drop_initial_steps", int)):
        if key in values:
            kwargs[key] = cast(values[key])
    return kwargs


def collect_summary_metrics(runs, split):
    data = {model: {metric: [] for metric in SUMMARY_METRICS} for model in MODELS}
    for run in runs.values():
        for entry in run["results_summary"]:
            if entry.get("split") != split:
                continue
            model = entry.get("model")
            if model not in data:
                continue
            for metric in SUMMARY_METRICS:
                if metric in entry:
                    data[model][metric].append(entry[metric])
    return data


def collect_rule_recovery(runs, split="test"):
    data = {cls: {param: [] for param in params} for cls, params in RULE_PARAMS.items()}
    accuracy = []
    for run in runs.values():
        micro = run["micro_rule_metrics"].get(split)
        if not micro:
            continue
        if "accuracy" in micro:
            accuracy.append(micro["accuracy"])
        for cls, comparison in micro.get("threshold_comparison", {}).items():
            if cls not in data:
                continue
            for param, err in comparison.get("error", {}).items():
                if param in data[cls]:
                    data[cls][param].append(abs(err))
    return data, accuracy


def collect_micro_class_metrics(
    runs, split="test", metrics=("f1", "accuracy", "recall", "specificity", "mcc", "brier", "jsd")
):
    """Per trader class: classification metrics of the micro rule learner
    (micro_rule_metrics.json), one sample per seed. Per-action metrics
    (recall/f1/specificity) are macro-averaged across actions."""
    data = {cls: {m: [] for m in metrics} for cls in CLASS_NAMES}
    for run in runs.values():
        micro = run["micro_rule_metrics"].get(split)
        if not micro:
            continue
        for cls, stats in micro.get("class_metrics", {}).items():
            if cls not in data:
                continue
            for m in metrics:
                value = stats.get(m)
                if value is None:
                    continue
                if isinstance(value, list):
                    value = float(np.mean(value))
                data[cls][m].append(value)
    return data


def collect_action_frequencies(runs, split="test"):
    """Per trader class, per action: ABM ground-truth vs learned-model
    action frequency, one sample per seed."""
    data = {
        cls: {"true": {action: [] for action in ACTION_LABELS}, "predicted": {action: [] for action in ACTION_LABELS}}
        for cls in CLASS_NAMES
    }
    for run in runs.values():
        micro = run["micro_rule_metrics"].get(split)
        if not micro:
            continue
        for cls, stats in micro.get("class_metrics", {}).items():
            if cls not in data:
                continue
            true_freq = stats.get("true_action_frequencies")
            pred_freq = stats.get("predicted_action_frequencies")
            if true_freq is None or pred_freq is None:
                continue
            for action, t_val, p_val in zip(ACTION_LABELS, true_freq, pred_freq):
                data[cls]["true"][action].append(t_val)
                data[cls]["predicted"][action].append(p_val)
    return data


def collect_trader_type_accuracy(runs, split):
    """Per model, per trader class (noise excluded): action-classification
    accuracy, one sample per seed. Reads metrics/trader_type_action_metrics.csv
    written by run_chiarella.py."""
    data = {model: {cls: [] for cls in TRADER_CLASSES} for model in MODELS}
    for run in runs.values():
        df = run["trader_type_action_metrics"]
        if df is None:
            continue
        split_df = df[df["split"] == split]
        for model in MODELS:
            model_df = split_df[split_df["model"] == model]
            for cls in TRADER_CLASSES:
                class_df = model_df[model_df["trader_class"] == cls]
                if class_df.empty:
                    continue
                data[model][cls].append(float(class_df["class_accuracy"].iloc[0]))
    return data


def collect_trader_type_scalar(runs, split, column):
    """Per model, per trader class (noise excluded): a scalar class-level
    column ("class_accuracy", "class_mcc" or "class_brier") from
    trader_type_action_metrics.csv, one sample per seed."""
    data = {model: {cls: [] for cls in TRADER_CLASSES} for model in MODELS}
    for run in runs.values():
        df = run["trader_type_action_metrics"]
        if df is None:
            continue
        split_df = df[df["split"] == split]
        for model in MODELS:
            model_df = split_df[split_df["model"] == model]
            for cls in TRADER_CLASSES:
                class_df = model_df[model_df["trader_class"] == cls]
                if class_df.empty:
                    continue
                data[model][cls].append(float(class_df[column].iloc[0]))
    return data


def collect_trader_type_f1_overall(runs, split):
    """Per model, per trader class (noise excluded): F1 macro-averaged across
    actions (sell/hold/buy), one sample per seed."""
    data = {model: {cls: [] for cls in TRADER_CLASSES} for model in MODELS}
    for run in runs.values():
        df = run["trader_type_action_metrics"]
        if df is None:
            continue
        split_df = df[df["split"] == split]
        for model in MODELS:
            model_df = split_df[split_df["model"] == model]
            for cls in TRADER_CLASSES:
                class_df = model_df[model_df["trader_class"] == cls]
                if class_df.empty:
                    continue
                data[model][cls].append(float(class_df["f1"].mean()))
    return data


def collect_trader_type_recall_overall(runs, split):
    """Per model, per trader class (noise excluded): recall macro-averaged
    across actions (sell/hold/buy), one sample per seed."""
    data = {model: {cls: [] for cls in TRADER_CLASSES} for model in MODELS}
    for run in runs.values():
        df = run["trader_type_action_metrics"]
        if df is None:
            continue
        split_df = df[df["split"] == split]
        for model in MODELS:
            model_df = split_df[split_df["model"] == model]
            for cls in TRADER_CLASSES:
                class_df = model_df[model_df["trader_class"] == cls]
                if class_df.empty:
                    continue
                data[model][cls].append(float(class_df["recall"].mean()))
    return data


def collect_trader_type_tnr_overall(runs, split):
    """Per model, per trader class (noise excluded): specificity (TNR)
    macro-averaged across actions (sell/hold/buy), one sample per seed."""
    data = {model: {cls: [] for cls in TRADER_CLASSES} for model in MODELS}
    for run in runs.values():
        df = run["trader_type_action_metrics"]
        if df is None or "specificity" not in df.columns:
            continue
        split_df = df[df["split"] == split]
        for model in MODELS:
            model_df = split_df[split_df["model"] == model]
            for cls in TRADER_CLASSES:
                class_df = model_df[model_df["trader_class"] == cls]
                if class_df.empty:
                    continue
                data[model][cls].append(float(class_df["specificity"].mean()))
    return data


def collect_trader_type_action_metric(runs, split, metric):
    """Per model, per trader class (noise excluded), per action: `metric`
    ("recall", "f1", "specificity" or "brier"), one sample per seed."""
    data = {
        model: {cls: {action: [] for action in ACTION_LABELS} for cls in TRADER_CLASSES}
        for model in MODELS
    }
    for run in runs.values():
        df = run["trader_type_action_metrics"]
        if df is None or metric not in df.columns:
            continue
        split_df = df[df["split"] == split]
        for model in MODELS:
            model_df = split_df[split_df["model"] == model]
            for cls in TRADER_CLASSES:
                class_df = model_df[model_df["trader_class"] == cls]
                for action in ACTION_LABELS:
                    row = class_df[class_df["action"] == action]
                    if row.empty:
                        continue
                    data[model][cls][action].append(float(row[metric].iloc[0]))
    return data


def plot_action_frequency(data, split, outdir):
    outpath = os.path.join(outdir, "ABM1_action_frequency_per_trader_class.png")
    ensure_dir(outpath)
    fig, axes = plt.subplots(1, len(TRADER_CLASSES), figsize=(4.5 * len(TRADER_CLASSES), 4.5), sharey=True)
    width = 0.32
    for ax, cls in zip(axes, TRADER_CLASSES):
        for i, action in enumerate(ACTION_LABELS):
            _draw_candlestick(ax, i - width / 2 - 0.02, data[cls]["true"][action], "#4C72B0", width=width)
            _draw_candlestick(ax, i + width / 2 + 0.02, data[cls]["predicted"][action], "#DD8452", width=width)
        ax.set_xticks(range(len(ACTION_LABELS)))
        ax.set_xticklabels(ACTION_LABELS)
        ax.set_title(cls.capitalize())
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis="y")
    axes[0].set_ylabel("Action frequency")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#4C72B0", alpha=0.55, label="ABM (true)"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#DD8452", alpha=0.55, label="Learned model"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05), fontsize=9)
    fig.suptitle(f"Buy/hold/sell frequency by trader class ({split}) across seeds", y=1.1)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_abm_ground_truth(weighted_data_dir, kind, train_frac=0.7, val_frac=0.15, drop_initial_steps=5,
                          micro_columns=None):
    """ABM2 ground truth (kind = "micro" or "macro") for the val/test splits,
    read from output/data_weighted/ and split as in run_chiarella.py."""
    macro_files = sorted(glob.glob(os.path.join(weighted_data_dir, "market_macro_run_*.csv")))
    micro_files = sorted(glob.glob(os.path.join(weighted_data_dir, "market_micro_run_*.csv")))
    if not macro_files or not micro_files:
        return {"validation": None, "test": None}
    if kind == "macro":
        macro_df = read_market_panel(macro_files)
        micro_df = pd.DataFrame(columns=["run", "time"])
    else:
        macro_df = read_market_panel(macro_files, usecols=["run", "time"])
        micro_df = read_market_panel(micro_files, usecols=micro_columns)
    bundle = split_by_time(
        micro_df, macro_df,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=1.0 - train_frac - val_frac,
        drop_initial_steps=drop_initial_steps,
    )
    return {"validation": getattr(bundle, f"val_{kind}"), "test": getattr(bundle, f"test_{kind}")}


STYLIZED_FACT_SOURCES = ["ABM"] + MODELS
STYLIZED_FACT_NAMES = [
    "return_autocorr_lag1",
    "return_autocorr_lag5",
    "return_autocorr_lag10",
    "sq_return_autocorr_lag1",
    "sq_return_autocorr_lag5",
    "sq_return_autocorr_lag10",
    "volatility_clustering_decay",
    "leverage_effect",
    "return_excess_kurtosis",
    "order_flow_sign_long_memory",
]


def _run_mean_autocorr(df, col, lag=1, transform=None):
    """Per-run lag-`lag` autocorrelation of `col` (optionally transformed),
    averaged across the runs in `df`."""
    values = []
    for _, run_df in df.sort_values(["run", "time"]).groupby("run"):
        series = run_df[col].to_numpy(dtype=float)
        if transform is not None:
            series = transform(series)
        ac = autocorr(series, lag)
        if not np.isnan(ac):
            values.append(ac)
    return float(np.mean(values)) if values else np.nan


def _excess_kurtosis(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return np.nan
    sigma = x.std()
    if sigma <= 1e-12:
        return np.nan
    return float(np.mean(((x - x.mean()) / sigma) ** 4) - 3.0)


def _pooled_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 2 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _leverage_effect(df, lag=1):
    """Pearson correlation between r_t and r_{t+lag}^2, pooled across runs.
    Real markets: negative (a price drop raises subsequent volatility more
    than an equal-sized rise)."""
    r_t_all, r_future_sq_all = [], []
    for _, run_df in df.sort_values(["run", "time"]).groupby("run"):
        r = run_df["return"].to_numpy(dtype=float)
        if len(r) <= lag:
            continue
        r_t_all.append(r[:-lag])
        r_future_sq_all.append(r[lag:] ** 2)
    if not r_t_all:
        return np.nan
    return _pooled_corr(np.concatenate(r_t_all), np.concatenate(r_future_sq_all))


def collect_stylized_facts(runs, split="test"):
    """Per source (the ABM reference plus each surrogate model): classic
    stylized-fact statistics of the macro trajectory, one sample per seed.

      - return_autocorr_lag1/5/10: linear autocorrelation of returns at
        lags 1, 5 and 10 (real markets: ~0 at every lag, i.e. market
        efficiency).
      - sq_return_autocorr_lag1/5/10: autocorrelation of squared returns at
        lags 1, 5 and 10 (real markets: >0 and decaying slowly with the
        lag, i.e. volatility clustering).
      - volatility_clustering_decay: sq_return_autocorr_lag1 minus the same
        autocorrelation at lag 5 -- how fast volatility clustering fades
        with the lag; real markets decay slowly (a small, near-zero value).
      - leverage_effect: correlation of r_t with r_{t+1}^2 (real markets:
        negative -- a price drop raises subsequent volatility more than an
        equal-sized rise).
      - return_excess_kurtosis: excess kurtosis of the return distribution
        (real markets: >0, i.e. fat tails).
      - order_flow_sign_long_memory: lag-1 autocorrelation of
        sign(aggregate_signed_demand) (real markets: positive and slowly
        decaying, i.e. buy/sell order flow clusters in runs).

    A surrogate model "reproduces" a stylized fact when its value is close
    to the ABM reference's own value for that seed -- not simply high or
    low, since the ABM (not zero, not one) is the target being matched.
    """
    data = {source: {fact: [] for fact in STYLIZED_FACT_NAMES} for source in STYLIZED_FACT_SOURCES}
    for run in runs.values():
        weighted_dir = os.path.join(run["run_dir"], "output", "data_weighted")
        macro_by_source = {"ABM": load_abm_ground_truth(weighted_dir, "macro", **_split_kwargs(run)).get(split)}
        for model in MODELS:
            macro_by_source[model] = _load_csv(os.path.join(weighted_dir, f"{split}_macro_{model.lower()}.csv"))

        for source, df in macro_by_source.items():
            if df is None or df.empty:
                continue
            returns = df["return"].to_numpy(dtype=float)

            ac1 = _run_mean_autocorr(df, "return", lag=1)
            if not np.isnan(ac1):
                data[source]["return_autocorr_lag1"].append(ac1)

            ac5 = _run_mean_autocorr(df, "return", lag=5)
            if not np.isnan(ac5):
                data[source]["return_autocorr_lag5"].append(ac5)

            ac10 = _run_mean_autocorr(df, "return", lag=10)
            if not np.isnan(ac10):
                data[source]["return_autocorr_lag10"].append(ac10)

            sq_ac1 = _run_mean_autocorr(df, "return", lag=1, transform=lambda v: v**2)
            if not np.isnan(sq_ac1):
                data[source]["sq_return_autocorr_lag1"].append(sq_ac1)

            sq_ac5 = _run_mean_autocorr(df, "return", lag=5, transform=lambda v: v**2)
            if not np.isnan(sq_ac5):
                data[source]["sq_return_autocorr_lag5"].append(sq_ac5)

            sq_ac10 = _run_mean_autocorr(df, "return", lag=10, transform=lambda v: v**2)
            if not np.isnan(sq_ac10):
                data[source]["sq_return_autocorr_lag10"].append(sq_ac10)

            if not np.isnan(sq_ac1) and not np.isnan(sq_ac5):
                data[source]["volatility_clustering_decay"].append(sq_ac1 - sq_ac5)

            leverage = _leverage_effect(df, lag=1)
            if not np.isnan(leverage):
                data[source]["leverage_effect"].append(leverage)

            kurt = _excess_kurtosis(returns)
            if not np.isnan(kurt):
                data[source]["return_excess_kurtosis"].append(kurt)

            flow_sign_ac1 = _run_mean_autocorr(df, "aggregate_signed_demand", lag=1, transform=np.sign)
            if not np.isnan(flow_sign_ac1):
                data[source]["order_flow_sign_long_memory"].append(flow_sign_ac1)
    return data


def _action_freqs_per_trader_class(df):
    freqs = {}
    for cls in CLASS_NAMES:
        sub = df[df["trader_class"] == cls]
        if len(sub) == 0:
            freqs[cls] = None
            continue
        counts = sub["action"].value_counts(normalize=True)
        freqs[cls] = {action: float(counts.get(i, 0.0)) for i, action in enumerate(ACTION_LABELS)}
    return freqs


MACRO_MODEL_SOURCES = ["ABM", "Pretrained", "MacroOnly", "Finetuned"]
MICRO_ACTION_COLUMNS = ["run", "time", "trader_class", "action"]
MACRO_SOURCE_COLORS = {
    "ABM": "#000000",
    "Pretrained": MODEL_STYLES["Pretrained"]["color"],
    "MacroOnly": MODEL_STYLES["MacroOnly"]["color"],
    "Finetuned": MODEL_STYLES["Finetuned"]["color"],
}


def collect_macro_action_frequencies(runs, split):
    """Per trader class, per action: ABM2 ground truth vs each of the three
    diff-sim variants, one sample per seed."""
    data = {
        source: {cls: {action: [] for action in ACTION_LABELS} for cls in CLASS_NAMES}
        for source in MACRO_MODEL_SOURCES
    }
    for run in runs.values():
        weighted_dir = os.path.join(run["run_dir"], "output", "data_weighted")

        gt = load_abm_ground_truth(
            weighted_dir, "micro", micro_columns=MICRO_ACTION_COLUMNS, **_split_kwargs(run),
        ).get(split)
        if gt is not None and len(gt) > 0:
            for cls, freqs in _action_freqs_per_trader_class(gt).items():
                if freqs is None:
                    continue
                for action in ACTION_LABELS:
                    data["ABM"][cls][action].append(freqs[action])

        for model in ("Pretrained", "MacroOnly", "Finetuned"):
            path = os.path.join(weighted_dir, f"{split}_micro_{model.lower()}.csv")
            if not os.path.exists(path):
                continue
            model_df = pd.read_csv(path, usecols=["trader_class", "action"])
            for cls, freqs in _action_freqs_per_trader_class(model_df).items():
                if freqs is None:
                    continue
                for action in ACTION_LABELS:
                    data[model][cls][action].append(freqs[action])
    return data


def _majority_action(actions):
    return int(actions.value_counts().idxmax())


def collect_joint_class_metrics(runs, split):
    """Joint fundamentalist+chartist correctness, one sample per seed.

    At each (run, time) step the agents of a class are reduced to one class
    action by majority vote; the (fundamentalist, chartist) pair is then one
    label among 3x3 = 9 joint classes.

    accuracy    : fraction of steps where both class actions are correct.
    recall, f1, specificity : per joint class (keyed by JOINT_ACTION_LABELS).
    f1_combined : F1 with TP/FP/FN pooled across the 9 joint classes.
    """
    accuracy = {model: [] for model in MODELS}
    recall = {model: {label: [] for label in JOINT_ACTION_LABELS} for model in MODELS}
    f1 = {model: {label: [] for label in JOINT_ACTION_LABELS} for model in MODELS}
    specificity = {model: {label: [] for label in JOINT_ACTION_LABELS} for model in MODELS}
    f1_combined = {model: [] for model in MODELS}

    for run in runs.values():
        for model, joined in _joined_gt_pred_by_model(run, split).items():
            if joined is None or joined.empty:
                continue
            a, r, f, s, fc = _joint_metrics_from_joined(joined)
            accuracy[model].append(a)
            for label in JOINT_ACTION_LABELS:
                recall[model][label].append(r[label])
                f1[model][label].append(f[label])
                specificity[model][label].append(s[label])
            f1_combined[model].append(fc)

    return accuracy, recall, f1, specificity, f1_combined


def _joined_gt_pred_by_model(run, split):
    """Per model: the (run, time)-indexed dataframe joining ground-truth and
    predicted majority-vote fundamentalist/chartist actions, for one seed."""
    weighted_dir = os.path.join(run["run_dir"], "output", "data_weighted")
    gt = load_abm_ground_truth(
        weighted_dir, "micro", micro_columns=MICRO_ACTION_COLUMNS, **_split_kwargs(run),
    ).get(split)
    result = {model: None for model in MODELS}
    if gt is None or len(gt) == 0:
        return result
    gt_class = (
        gt[gt["trader_class"].isin(TRADER_CLASSES)]
        .groupby(["run", "time", "trader_class"])["action"]
        .apply(_majority_action)
        .unstack("trader_class")
        .dropna()
    )
    if gt_class.empty or not set(TRADER_CLASSES).issubset(gt_class.columns):
        return result

    for model in MODELS:
        path = os.path.join(weighted_dir, f"{split}_micro_{model.lower()}.csv")
        if not os.path.exists(path):
            continue
        pred_df = pd.read_csv(path, usecols=MICRO_ACTION_COLUMNS)
        pred_df = pred_df[pred_df["trader_class"].isin(TRADER_CLASSES)]
        pred_class = (
            pred_df.groupby(["run", "time", "trader_class"])["action"]
            .apply(_majority_action)
            .unstack("trader_class")
            .dropna()
        )
        if pred_class.empty or not set(TRADER_CLASSES).issubset(pred_class.columns):
            continue
        joined = gt_class.join(pred_class, how="inner", lsuffix="_true", rsuffix="_pred")
        result[model] = joined
    return result


def _joint_metrics_from_joined(joined):
    """accuracy (float), recall (dict[label]->float), f1 (dict[label]->float),
    specificity (dict[label]->float), f1_combined (float) for one
    (run, time)-indexed true/pred dataframe."""
    fund_correct = joined["fundamentalist_true"] == joined["fundamentalist_pred"]
    chart_correct = joined["chartist_true"] == joined["chartist_pred"]
    accuracy = float((fund_correct & chart_correct).mean())

    n_actions = len(ACTION_LABELS)
    true_joint = joined["fundamentalist_true"].to_numpy() * n_actions + joined["chartist_true"].to_numpy()
    pred_joint = joined["fundamentalist_pred"].to_numpy() * n_actions + joined["chartist_pred"].to_numpy()

    n_total = len(true_joint)
    recall, f1, specificity = {}, {}, {}
    total_tp = total_fn = total_fp = 0
    for class_idx, label in enumerate(JOINT_ACTION_LABELS):
        true_is_class = true_joint == class_idx
        pred_is_class = pred_joint == class_idx
        tp = int((true_is_class & pred_is_class).sum())
        fn = int((true_is_class & ~pred_is_class).sum())
        fp = int((~true_is_class & pred_is_class).sum())
        tn = n_total - tp - fn - fp
        r = tp / max(tp + fn, 1)
        p = tp / max(tp + fp, 1)
        f = 2 * p * r / max(p + r, 1e-8)
        recall[label] = r
        f1[label] = f
        specificity[label] = tn / max(tn + fp, 1)
        total_tp += tp
        total_fn += fn
        total_fp += fp

    combined_r = total_tp / max(total_tp + total_fn, 1)
    combined_p = total_tp / max(total_tp + total_fp, 1)
    f1_combined = 2 * combined_p * combined_r / max(combined_p + combined_r, 1e-8)
    return accuracy, recall, f1, specificity, f1_combined


def plot_macro_action_frequency(data, split, outdir):
    outpath = os.path.join(outdir, "micro", "micro_action_frequency_per_trader_class.png")
    ensure_dir(outpath)
    n_sources = len(MACRO_MODEL_SOURCES)
    width = 0.8 / n_sources
    fig, axes = plt.subplots(1, len(TRADER_CLASSES), figsize=(5 * len(TRADER_CLASSES), 4.5), sharey=True)
    for ax, cls in zip(axes, TRADER_CLASSES):
        for i, action in enumerate(ACTION_LABELS):
            for si, source in enumerate(MACRO_MODEL_SOURCES):
                position = i + (si - (n_sources - 1) / 2) * width
                _draw_candlestick(
                    ax, position, data[source][cls][action], MACRO_SOURCE_COLORS[source], width=width * 0.9
                )
        ax.set_xticks(range(len(ACTION_LABELS)))
        ax.set_xticklabels(ACTION_LABELS)
        ax.set_title(cls.capitalize())
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis="y")
    axes[0].set_ylabel("Action frequency")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_trader_type_accuracy(data, split, outdir):
    """Per trader class (noise excluded), grouped by model: action-classification
    accuracy candlestick spread across seeds."""
    _plot_trader_type_scalar(data, split, outdir, "accuracy", "Accuracy" + UP, ylim=(0, 1))


def _plot_trader_type_scalar(data, split, outdir, metric_key, metric_label, ylim=None):
    """Per trader class (noise excluded), grouped by model: candlestick spread
    of one class-level scalar metric across seeds."""
    outpath = os.path.join(outdir, "micro", f"micro_trader_type_{metric_key}.png")
    ensure_dir(outpath)
    width = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for ci, cls in enumerate(TRADER_CLASSES):
        for mi, model in enumerate(MODELS):
            position = ci + (mi - (len(MODELS) - 1) / 2) * width
            _draw_candlestick(ax, position, data[model][cls], MODEL_STYLES[model]["color"], width=width * 0.9)
    ax.set_xticks(range(len(TRADER_CLASSES)))
    ax.set_xticklabels([c.capitalize() for c in TRADER_CLASSES], fontsize=14)
    if ylim is not None:
        ax.set_ylim(*ylim)
        if ylim[0] < 0 < ylim[1]:
            ax.axhline(0, color="black", linewidth=0.8, alpha=0.5, zorder=1)
    ax.set_ylabel(metric_label, fontsize=16)
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_trader_type_mcc(data, split, outdir):
    _plot_trader_type_scalar(data, split, outdir, "mcc", "MCC" + UP, ylim=(-1, 1))


def plot_trader_type_brier(data, split, outdir):
    _plot_trader_type_scalar(data, split, outdir, "brier", "Brier" + DOWN)


def _plot_trader_type_scalar_per_trader_class(data, split, outdir, metric_key, metric_label, zero_line=False):
    """One figure per trader class, each with its own y-axis scale."""
    for cls in TRADER_CLASSES:
        outpath = os.path.join(outdir, "micro", f"micro_trader_type_{metric_key}_{cls}.png")
        ensure_dir(outpath)
        fig, ax = plt.subplots(figsize=(4, 4.5))
        for mi, model in enumerate(MODELS):
            _draw_candlestick(ax, mi, data[model][cls], MODEL_STYLES[model]["color"], width=0.5)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=15)
        if zero_line:
            ax.axhline(0, color="black", linewidth=0.8, alpha=0.5, zorder=1)
        ax.set_ylabel(metric_label)
        ax.set_title(f"{split.capitalize()}: {cls.capitalize()} {_plain(metric_label).lower()} across seeds (own scale)")
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(outpath, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_trader_type_mcc_per_trader_class(data, split, outdir):
    _plot_trader_type_scalar_per_trader_class(data, split, outdir, "mcc", "MCC" + UP, zero_line=True)


def plot_trader_type_brier_per_trader_class(data, split, outdir):
    _plot_trader_type_scalar_per_trader_class(data, split, outdir, "brier", "Brier" + DOWN)


def _plot_trader_type_action_metric(data, split, outdir, metric_name, metric_label, filename_metric=None):
    """One subplot per trader class (noise excluded); within each, `metric_name`
    per action (sell/hold/buy), grouped by model, candlestick spread across seeds."""
    filename_metric = filename_metric or metric_name
    outpath = os.path.join(outdir, "micro", f"micro_trader_type_{filename_metric}.png")
    ensure_dir(outpath)
    width = 0.8 / len(MODELS)
    fig, axes = plt.subplots(1, len(TRADER_CLASSES), figsize=(5.5 * len(TRADER_CLASSES), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cls in zip(axes, TRADER_CLASSES):
        for ai, action in enumerate(ACTION_LABELS):
            for mi, model in enumerate(MODELS):
                position = ai + (mi - (len(MODELS) - 1) / 2) * width
                _draw_candlestick(
                    ax, position, data[model][cls][action], MODEL_STYLES[model]["color"], width=width * 0.9
                )
        ax.set_xticks(range(len(ACTION_LABELS)))
        ax.set_xticklabels(ACTION_LABELS, fontsize=14)
        ax.set_ylim(0, 1)
        ax.set_title(cls.capitalize(), fontsize=14)
        ax.tick_params(axis="y", labelsize=13)
        ax.grid(True, alpha=0.3, axis="y")
    axes[0].set_ylabel(metric_label, fontsize=16)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_trader_type_accuracy_per_action(data, split, outdir):
    """Per-action (one-vs-rest) accuracy, one subplot per trader class."""
    _plot_trader_type_action_metric(
        data, split, outdir, "accuracy", "Accuracy" + UP, filename_metric="accuracy_per_action"
    )


def plot_trader_type_recall_per_action(data, split, outdir):
    """Per-action recall, one subplot per trader class."""
    _plot_trader_type_action_metric(
        data, split, outdir, "recall", "Recall" + UP, filename_metric="recall_per_action"
    )


def plot_trader_type_recall(data, split, outdir):
    """Per trader class, grouped by model: recall macro-averaged across actions."""
    _plot_trader_type_scalar(data, split, outdir, "recall", "Recall" + UP, ylim=(0, 1))


def plot_trader_type_tnr_per_action(data, split, outdir):
    """Per-action specificity (TNR), one subplot per trader class."""
    _plot_trader_type_action_metric(
        data, split, outdir, "specificity", "TNR" + UP, filename_metric="tnr_per_action"
    )


def plot_trader_type_tnr(data, split, outdir):
    """Per trader class, grouped by model: specificity macro-averaged across actions."""
    _plot_trader_type_scalar(data, split, outdir, "tnr", "TNR" + UP, ylim=(0, 1))


def plot_trader_type_f1_per_action(data, split, outdir):
    """Per-action F1, one subplot per trader class."""
    _plot_trader_type_action_metric(data, split, outdir, "f1", "F1" + UP, filename_metric="f1_per_action")


def plot_trader_type_brier_per_action(data, split, outdir):
    """Per-action (one-vs-rest) Brier score, one subplot per trader class."""
    _plot_trader_type_action_metric(
        data, split, outdir, "brier", "Brier" + DOWN, filename_metric="brier_per_action"
    )


def plot_trader_type_f1(data, split, outdir):
    """Per trader class, grouped by model: F1 macro-averaged across actions."""
    _plot_trader_type_scalar(data, split, outdir, "f1", "F1" + UP, ylim=(0, 1))


def _plot_joint_per_model(data, split, outdir, metric_name, ylabel, title):
    """Single candlestick per model for a pooled fundamentalist/chartist metric."""
    outpath = os.path.join(outdir, "micro", f"micro_trader_type_joint_{metric_name}.png")
    ensure_dir(outpath)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for i, model in enumerate(MODELS):
        _draw_candlestick(ax, i, data[model], MODEL_STYLES[model]["color"])
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{split.capitalize()}: {title}, across seeds")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_joint_trader_type_accuracy(data, split, outdir):
    """Fraction of (run, time) steps where fundamentalist AND chartist were both predicted correctly."""
    _plot_joint_per_model(
        data, split, outdir, "accuracy", "Joint accuracy" + UP, "fundamentalist AND chartist both correct"
    )


def _plot_joint_action_metric(data, split, outdir, metric_name, metric_label):
    outpath = os.path.join(outdir, "micro", f"micro_trader_type_joint_{metric_name}.png")
    ensure_dir(outpath)
    width = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(1.7 * len(JOINT_ACTION_LABELS), 4.8))
    for li, label in enumerate(JOINT_ACTION_LABELS):
        for mi, model in enumerate(MODELS):
            position = li + (mi - (len(MODELS) - 1) / 2) * width
            _draw_candlestick(ax, position, data[model][label], MODEL_STYLES[model]["color"], width=width * 0.9)
    ax.set_xticks(range(len(JOINT_ACTION_LABELS)))
    ax.set_xticklabels(JOINT_ACTION_LABELS, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel(metric_label)
    ax.set_title(
        f"{split.capitalize()}: joint {_plain(metric_label).lower()} by (fundamentalist/chartist) "
        f"action pair -- all 9 joint classes, across seeds"
    )
    ax.grid(True, alpha=0.3, axis="y")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=MODEL_STYLES[m]["color"], alpha=0.55, label=MODEL_LABELS[m]) for m in MODELS
    ]
    ax.legend(handles=handles)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_joint_trader_type_recall(data, split, outdir):
    _plot_joint_action_metric(data, split, outdir, "recall", "Recall" + UP)


def plot_joint_trader_type_f1(data, split, outdir):
    _plot_joint_action_metric(data, split, outdir, "f1", "F1" + UP)


def plot_joint_trader_type_f1_combined(data, split, outdir):
    """Joint F1 pooled across the 9 joint classes."""
    _plot_joint_per_model(
        data, split, outdir, "f1_combined", "Joint F1 (pooled)" + UP, "joint fundamentalist/chartist F1"
    )


def collect_closed_loop(runs):
    data = {metric: [] for metric in CLOSED_LOOP_METRICS}
    for run in runs.values():
        cl = run["closed_loop_summary"]
        if not cl:
            continue
        for metric in CLOSED_LOOP_METRICS:
            if metric in cl:
                data[metric].append(cl[metric])
    return data


def _shared_exponent(values):
    """Power-of-ten exponent of the largest-magnitude value in `values`,
    used so a whole axis can share one "x10^exp" instead of repeating it
    on every tick label."""
    magnitudes = np.abs(np.asarray(values, dtype=float))
    magnitudes = magnitudes[magnitudes > 0]
    if magnitudes.size == 0:
        return 0
    return int(np.floor(np.log10(magnitudes.max())))


def _mantissa_str(value, exponent, max_sig_figs=3):
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    mantissa = round(abs(value) / 10**exponent, max_sig_figs - 1)
    mantissa_str = f"{mantissa:.{max_sig_figs - 1}f}".rstrip("0").rstrip(".")
    return f"{sign}{mantissa_str}"


def _set_power_notation_yaxis(ax, values, max_sig_figs=3):
    """Format y-tick labels as plain mantissas and, if the shared exponent
    isn't 0, write the "x10^exp" once above the axis instead of on every
    tick label."""
    exponent = _shared_exponent(values)
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: _mantissa_str(value, exponent, max_sig_figs))
    )
    if exponent != 0:
        ax.text(
            0.0, 1.02, f"$\\times10^{{{exponent}}}$",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=11,
        )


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


def plot_summary_candlesticks(data, split, outdir, metrics=SUMMARY_METRICS):
    for metric in metrics:
        outpath = os.path.join(outdir, "macro", f"macro_{metric}.png")
        ensure_dir(outpath)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for i, model in enumerate(MODELS):
            _draw_candlestick(ax, i, data[model][metric], MODEL_STYLES[model]["color"])
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=15, fontsize=14)
        ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=16)
        ax.tick_params(axis="y", labelsize=13)
        all_values = [v for model in MODELS for v in data[model][metric]]
        _set_power_notation_yaxis(ax, all_values)
        ax.grid(True, alpha=0.3)
        fig.subplots_adjust(left=0.2, right=0.97, bottom=0.16, top=0.90)
        fig.savefig(outpath, dpi=150)
        plt.close(fig)


def plot_legend(outdir):
    """Standalone model legend, shared by the paper figures."""
    outpath = os.path.join(outdir, "legend_chiarella.png")
    ensure_dir(outpath)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=MODEL_STYLES[model]["color"], alpha=0.55, label=MODEL_LABELS[model])
        for model in MODELS
    ]
    fig, ax = plt.subplots(figsize=(6, 0.8))
    ax.axis("off")
    ax.legend(
        handles=handles,
        loc="center",
        ncol=len(MODELS),
        frameon=False,
        fontsize=12,
        handlelength=1.5,
        handleheight=1.0,
        columnspacing=2.0,
        handletextpad=0.5,
    )
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)


def plot_restarted_errors(df, outdir):
    for metric, label in RESTARTED_METRIC_LABELS.items():
        outpath = os.path.join(outdir, "macro", f"macro_{metric}.png")
        ensure_dir(outpath)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for i, model in enumerate(MODELS):
            _draw_candlestick(ax, i, df.loc[df.model == model, metric], MODEL_STYLES[model]["color"])
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=15, fontsize=14)
        ax.set_ylabel(label, fontsize=16)
        ax.tick_params(axis="y", labelsize=13)
        ax.grid(True, alpha=0.3)
        fig.subplots_adjust(left=0.2, right=0.97, bottom=0.16, top=0.90)
        fig.savefig(outpath, dpi=150)
        plt.close(fig)
        print(f"Saved {outpath}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--pattern", default="market_[0-9]*")
    parser.add_argument("--outdir", default=None, help="Default: <results_dir>/plots")
    parser.add_argument(
        "--all_plots",
        action="store_true",
        help="Also generate the per-class (_fundamentalist/_chartist) MCC and Brier plots",
    )
    restarted = parser.add_mutually_exclusive_group()
    restarted.add_argument("--restarted", action="store_true",
                           help="Evaluate test-start rollouts and plot the relative macro errors (Figure 4).")
    restarted.add_argument("--restarted_csv", help="Plot test-start macro errors from a saved eval_pct.csv.")
    args = parser.parse_args()
    if args.outdir is None:
        args.outdir = os.path.join(args.results_dir, "plots")

    if args.restarted_csv:
        plot_restarted_errors(pd.read_csv(args.restarted_csv), args.outdir)
        return

    runs = load_runs(args.results_dir, args.pattern)
    if not runs:
        raise SystemExit(f"No results_summary.json found under {args.results_dir}/{args.pattern}/metrics/")
    print(f"Loaded {len(runs)} run(s): {', '.join(runs)}")

    plot_legend(args.outdir)

    for split in SPLITS:
        split_data = collect_summary_metrics(runs, split)
        plot_summary_candlesticks(split_data, split, args.outdir)
        plot_action_frequency(collect_action_frequencies(runs, split), split, args.outdir)
        plot_macro_action_frequency(collect_macro_action_frequencies(runs, split), split, args.outdir)
        plot_trader_type_accuracy(collect_trader_type_accuracy(runs, split), split, args.outdir)
        plot_trader_type_accuracy_per_action(
            collect_trader_type_action_metric(runs, split, "accuracy"), split, args.outdir
        )
        plot_trader_type_recall_per_action(
            collect_trader_type_action_metric(runs, split, "recall"), split, args.outdir
        )
        plot_trader_type_f1_per_action(
            collect_trader_type_action_metric(runs, split, "f1"), split, args.outdir
        )
        plot_trader_type_recall(collect_trader_type_recall_overall(runs, split), split, args.outdir)
        plot_trader_type_f1(collect_trader_type_f1_overall(runs, split), split, args.outdir)
        if any(
            run["trader_type_action_metrics"] is not None
            and "specificity" in run["trader_type_action_metrics"].columns
            for run in runs.values()
        ):
            plot_trader_type_tnr_per_action(
                collect_trader_type_action_metric(runs, split, "specificity"), split, args.outdir
            )
            plot_trader_type_tnr(collect_trader_type_tnr_overall(runs, split), split, args.outdir)
        else:
            print(
                "Skipping TNR/specificity plots: no run has a 'specificity' column in "
                "trader_type_action_metrics.csv yet -- rerun run_chiarella.py to regenerate it."
            )
        if any(
            run["trader_type_action_metrics"] is not None
            and "brier" in run["trader_type_action_metrics"].columns
            for run in runs.values()
        ):
            plot_trader_type_brier_per_action(
                collect_trader_type_action_metric(runs, split, "brier"), split, args.outdir
            )
        else:
            print(
                "Skipping per-action Brier plot: no run has a 'brier' column in "
                "trader_type_action_metrics.csv. Rerun run_chiarella.py to regenerate the metrics."
            )
        trader_type_mcc = collect_trader_type_scalar(runs, split, "class_mcc")
        trader_type_brier = collect_trader_type_scalar(runs, split, "class_brier")
        plot_trader_type_mcc(trader_type_mcc, split, args.outdir)
        plot_trader_type_brier(trader_type_brier, split, args.outdir)
        if args.all_plots:
            plot_trader_type_mcc_per_trader_class(trader_type_mcc, split, args.outdir)
            plot_trader_type_brier_per_trader_class(trader_type_brier, split, args.outdir)

        joint_accuracy, joint_recall, joint_f1, _joint_specificity, joint_f1_combined = collect_joint_class_metrics(runs, split)
        plot_joint_trader_type_f1(joint_f1, split, args.outdir)
        if args.all_plots:
            plot_joint_trader_type_accuracy(joint_accuracy, split, args.outdir)
            plot_joint_trader_type_recall(joint_recall, split, args.outdir)
            plot_joint_trader_type_f1_combined(joint_f1_combined, split, args.outdir)

    if args.restarted:
        from Chiarella.utilities.restarted_metrics import compute_restarted_metrics

        errors = compute_restarted_metrics(run["run_dir"] for run in runs.values())
        errors.to_csv(os.path.join(args.outdir, "eval_pct.csv"), index=False)
        plot_restarted_errors(errors, args.outdir)

    print(f"Saved plots to {args.outdir}")


if __name__ == "__main__":
    main()
