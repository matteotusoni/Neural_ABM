import argparse
import os
import re

import numpy as np
import pandas as pd

from plot_chiarella import (
    JOINT_ACTION_LABELS,
    MODEL_LABELS,
    MODELS,
    STYLIZED_FACT_SOURCES,
    TRADER_CLASSES,
    _load_csv,
    _load_json,
    collect_joint_class_metrics,
    collect_micro_class_metrics,
    collect_stylized_facts,
    collect_summary_metrics,
    collect_trader_type_accuracy,
    collect_trader_type_f1_overall,
    collect_trader_type_recall_overall,
    collect_trader_type_scalar,
    collect_trader_type_tnr_overall,
    load_abm_ground_truth,
    load_runs,
    _split_kwargs,
)

SUMMARY_METRIC_LABELS = {
    "loss_loss_price": "Price loss",
    "price_mae": "Price MAE",
    "return_mae": "Return MAE",
    "volatility_mae": "Volatility MAE",
    "mispricing_mae": "Mispricing MAE",
    "aggregate_signed_demand_mae": "Aggregate signed demand MAE",
    "total_volume_mae": "Total volume MAE",
}
# Relative MAE (%) of the closed-loop macro rollout: 100 * sum|model - ABM| / sum|ABM| over the
# split's steps (same definition as the restarted evaluation).
SUMMARY_PCT_LABELS = {
    "price": "Price MAE (\\%)",
    "return": "Return MAE (\\%)",
    "volatility": "Volatility MAE (\\%)",
    "mispricing": "Mispricing MAE (\\%)",
    "aggregate_signed_demand": "Aggregate signed demand MAE (\\%)",
    "total_volume": "Total volume MAE (\\%)",
}
MICRO_CLASS_METRIC_LABELS = {
    "f1": "F1",
    "accuracy": "Accuracy",
    "recall": "Recall",
    "specificity": "TNR",
    "mcc": "MCC",
    "brier": "Brier score",
    "bss": "BSS",
    "jsd": "JSD (predicted vs.\\ true action freq.)",
}
MICRO_CLASS_METRIC_DECIMALS = {
    "f1": 3,
    "accuracy": 3,
    "recall": 3,
    "specificity": 3,
    "mcc": 3,
    "brier": 3,
    "bss": 3,
    "jsd": 5,
}
STYLIZED_FACT_LABELS = {
    "return_autocorr_lag1": "Return autocorrelation (lag 1)",
    "return_autocorr_lag5": "Return autocorrelation (lag 5)",
    "return_autocorr_lag10": "Return autocorrelation (lag 10)",
    "sq_return_autocorr_lag1": "Squared-return autocorrelation (lag 1)",
    "sq_return_autocorr_lag5": "Squared-return autocorrelation (lag 5)",
    "sq_return_autocorr_lag10": "Squared-return autocorrelation (lag 10)",
    "volatility_clustering_decay": "Volatility clustering decay",
    "leverage_effect": "Leverage effect",
    "return_excess_kurtosis": "Return excess kurtosis",
    "order_flow_sign_long_memory": "Order flow sign long memory",
}


CALIBRATED_MODEL = "Calibrated"


def add_calibrated_model(runs):
    """Add the calibrated ABM1 as one more model column: its results_summary and trader-type
    metrics (written by src/Chiarella/calibration/eval_calibrated_abm1.py under <seed>/calibration_indep/metrics) are
    merged into each run. MODELS is shared with plot_chiarella, so the collectors pick it up."""
    MODELS.append(CALIBRATED_MODEL)
    STYLIZED_FACT_SOURCES.append(CALIBRATED_MODEL)
    MODEL_LABELS[CALIBRATED_MODEL] = "ABM1 calibrated"
    for run_id, run in runs.items():
        metrics_dir = os.path.join(run["run_dir"], "calibration_indep", "metrics")
        summary = _load_json(os.path.join(metrics_dir, "results_summary.json"))
        trader_type = _load_csv(os.path.join(metrics_dir, "trader_type_action_metrics.csv"))
        if summary is None or trader_type is None:
            print(f"Warning: no calibrated ABM1 metrics for {run_id} (run src/Chiarella/calibration/eval_calibrated_abm1.py)")
            continue
        run["results_summary"] = run["results_summary"] + summary
        if run["trader_type_action_metrics"] is not None:
            trader_type = pd.concat([run["trader_type_action_metrics"], trader_type], ignore_index=True)
        run["trader_type_action_metrics"] = trader_type


def collect_trader_type_bss(runs, split, brier):
    """Per model, per trader class: Brier Skill Score BSS = 1 - BS / BS_ref, one sample per seed.
    BS_ref is the multiclass Brier of the climatological forecast (constant p = true action
    frequencies f of that trader class on the split): BS_ref = 1 - sum_a f_a^2. The frequencies
    come from <seed>/metrics/trader_type_action_metrics_<split>.json and are the same for every
    model (same ABM2 states). BSS > 0 beats climatology, 1 = perfect."""
    bs_ref = {cls: [] for cls in TRADER_CLASSES}
    for run_id in runs:
        path = os.path.join(runs[run_id]["run_dir"], "metrics", f"trader_type_action_metrics_{split}.json")
        data = _load_json(path)
        if data is None:
            raise SystemExit(f"BSS needs {path} (true action frequencies), not found")
        class_metrics = data["Finetuned"]["class_metrics"]
        for cls in TRADER_CLASSES:
            freqs = np.asarray(class_metrics[cls]["true_action_frequencies"], dtype=np.float64)
            bs_ref[cls].append(1.0 - float(np.sum(freqs ** 2)))
    bss = {}
    for model in MODELS:
        bss[model] = {}
        for cls in TRADER_CLASSES:
            if len(brier[model][cls]) != len(bs_ref[cls]):
                raise SystemExit(f"BSS: {model}/{cls} has {len(brier[model][cls])} Brier samples "
                                 f"but {len(bs_ref[cls])} seeds")
            bss[model][cls] = [1.0 - bs / ref for bs, ref in zip(brier[model][cls], bs_ref[cls])]
    return bss


def _models_caption():
    labels = [MODEL_LABELS[m] for m in MODELS]
    return ", ".join(labels[:-1]) + ", and " + labels[-1]


def collect_summary_pct(runs, split):
    """Per model, per macro column: relative MAE (%) of the <split>_macro_<model>.csv rollout
    against the ABM2 ground truth, one sample per seed."""
    data = {model: {col: [] for col in SUMMARY_PCT_LABELS} for model in MODELS}
    for run in runs.values():
        weighted_dir = os.path.join(run["run_dir"], "output", "data_weighted")
        gt = load_abm_ground_truth(weighted_dir, "macro", **_split_kwargs(run)).get(split)
        if gt is None or gt.empty:
            continue
        for model in MODELS:
            pred = _load_csv(os.path.join(weighted_dir, f"{split}_macro_{model.lower()}.csv"))
            if pred is None or pred.empty:
                continue
            merged = gt.merge(pred, on=["run", "time"], suffixes=("_abm", "_pred"))
            for col in SUMMARY_PCT_LABELS:
                true = merged[f"{col}_abm"].to_numpy(dtype=float)
                err = np.abs(merged[f"{col}_pred"].to_numpy(dtype=float) - true)
                data[model][col].append(float(100 * err.sum() / np.abs(true).sum()))
    return data


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None
    return float(arr.mean()), float(arr.std())


def _format_value(stats, decimals):
    if stats is None:
        return "--"
    mean, std = stats
    return f"{mean:.{decimals}f} $\\pm$ {std:.{decimals}f}"


def _best_model(per_model_values, higher_is_better):
    means = {}
    for model in MODELS:
        stats = _mean_std(per_model_values.get(model, []))
        if stats is not None:
            means[model] = stats[0]
    if not means:
        return None
    return max(means, key=means.get) if higher_is_better else min(means, key=means.get)


def _closest_to_reference(per_model_values, reference_values):
    """Model whose mean is closest to the ABM reference mean."""
    ref_stats = _mean_std(reference_values)
    if ref_stats is None:
        return None
    ref_mean = ref_stats[0]
    distances = {}
    for model in MODELS:
        stats = _mean_std(per_model_values.get(model, []))
        if stats is not None:
            distances[model] = abs(stats[0] - ref_mean)
    if not distances:
        return None
    return min(distances, key=distances.get)


def _model_cells(per_model_values, best, decimals):
    """One "& value" cell per model (best in bold), the last one ending the row."""
    cells = []
    for i, model in enumerate(MODELS):
        stats = _mean_std(per_model_values.get(model, []))
        text = _format_value(stats, decimals)
        if stats is not None and model == best:
            text = r"\textbf{" + text + "}"
        end = r" \\" if i == len(MODELS) - 1 else ""
        cells.append(f"& {text}{end}")
    return cells


def stylized_fact_row(label, abm_values, per_model_values, decimals=3):
    """A row comparing the ABM's own stylized-fact value (first column,
    never bolded) against each surrogate model -- the model closest to the
    ABM reference is set in bold."""
    best = _closest_to_reference(per_model_values, abm_values)
    lines = [label, f"& {_format_value(_mean_std(abm_values), decimals)}"]
    return "\n".join(lines + _model_cells(per_model_values, best, decimals))


def _section_header(title, colspan=4):
    return r"\multicolumn{" + str(colspan) + r"}{l}{\textit{" + title + r"}} \\"


def comparison_row(label, per_model_values, higher_is_better, decimals=3):
    """A row with one value per model, best model in bold."""
    best = _best_model(per_model_values, higher_is_better)
    return "\n".join([label] + _model_cells(per_model_values, best, decimals))


def single_value_row(label, values, decimals=4):
    """A row with one pooled value (no per-model comparison), spanning all
    three model columns -- no bolding since there's nothing to compare."""
    text = _format_value(_mean_std(values), decimals)
    return label + "\n& " + r"\multicolumn{" + str(len(MODELS)) + r"}{c}{" + text + r"} \\"


def scalar_row(label, values, decimals=4):
    """A plain two-column (label, value) row for a table with no per-model
    comparison columns."""
    text = _format_value(_mean_std(values), decimals)
    return f"{label} & {text}" + r" \\"


def _add_section(rows, title, section_rows, colspan=4, rowcolor=False):
    if rows:
        rows.append("")
        rows.append(r"\midrule")
        if not rowcolor:
            rows.append("")
    if rowcolor:
        rows.append(r"\rowcolor{gray!10}")
    rows.append(_section_header(title, colspan=colspan))
    rows.append("")
    for i, row in enumerate(section_rows):
        rows.append(row)
        if i != len(section_rows) - 1:
            rows.append("")


def _label_tag(results_dir):
    """Sanitize the results directory name into a LaTeX-label-safe tag, so
    tables generated from different results directories don't collide when
    included in the same document."""
    name = os.path.basename(os.path.normpath(results_dir))
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _main_table_sections(runs, split):
    """Row data for build_table: one
    (section_title, [(label, per_model_values, higher_is_better, decimals), ...])
    pair per section."""
    summary = collect_summary_metrics(runs, split)
    summary_pct = collect_summary_pct(runs, split)
    summary_rows = [
        (SUMMARY_METRIC_LABELS["loss_loss_price"], {m: summary[m]["loss_loss_price"] for m in MODELS}, False, 4)
    ] + [
        (label, {m: summary_pct[m][col] for m in MODELS}, False, 2)
        for col, label in SUMMARY_PCT_LABELS.items()
    ]

    f1_overall = collect_trader_type_f1_overall(runs, split)
    accuracy = collect_trader_type_accuracy(runs, split)
    recall_overall = collect_trader_type_recall_overall(runs, split)
    tnr_overall = collect_trader_type_tnr_overall(runs, split)
    mcc = collect_trader_type_scalar(runs, split, "class_mcc")
    brier = collect_trader_type_scalar(runs, split, "class_brier")
    bss = collect_trader_type_bss(runs, split, brier)
    class_sections = [
        (
            f"{cls.capitalize()} classification",
            [
                ("F1", {m: f1_overall[m][cls] for m in MODELS}, True, 3),
                ("Accuracy", {m: accuracy[m][cls] for m in MODELS}, True, 3),
                ("Recall", {m: recall_overall[m][cls] for m in MODELS}, True, 3),
                ("TNR", {m: tnr_overall[m][cls] for m in MODELS}, True, 3),
                ("MCC", {m: mcc[m][cls] for m in MODELS}, True, 3),
                ("Brier score", {m: brier[m][cls] for m in MODELS}, False, 3),
                ("BSS", {m: bss[m][cls] for m in MODELS}, True, 3),
            ],
        )
        for cls in TRADER_CLASSES
    ]

    joint_accuracy, joint_recall, joint_f1, joint_specificity, _joint_f1_combined = collect_joint_class_metrics(
        runs, split
    )
    joint_f1_macro = {
        model: [float(np.mean([joint_f1[model][label][i] for label in JOINT_ACTION_LABELS]))
                for i in range(len(joint_accuracy[model]))]
        for model in MODELS
    }
    joint_recall_macro = {
        model: [float(np.mean([joint_recall[model][label][i] for label in JOINT_ACTION_LABELS]))
                for i in range(len(joint_accuracy[model]))]
        for model in MODELS
    }
    joint_tnr_macro = {
        model: [float(np.mean([joint_specificity[model][label][i] for label in JOINT_ACTION_LABELS]))
                for i in range(len(joint_accuracy[model]))]
        for model in MODELS
    }
    joint_section = (
        "Joint classification (fundamentalist & chartist together)",
        [
            ("F1", joint_f1_macro, True, 3),
            ("Accuracy", joint_accuracy, True, 3),
            ("Recall", joint_recall_macro, True, 3),
            ("TNR", joint_tnr_macro, True, 3),
        ],
    )

    return [("Summary macro market metrics", summary_rows)] + class_sections + [joint_section]


def build_table(runs, split, label_tag=""):
    rows = []
    for title, section_rows in _main_table_sections(runs, split):
        _add_section(
            rows,
            title.replace("&", r"\&"),
            [
                comparison_row(label, per_model_values, higher_is_better=higher_is_better, decimals=decimals)
                for label, per_model_values, higher_is_better, decimals in section_rows
            ],
            colspan=len(MODELS) + 1,
            rowcolor=True,
        )

    body = "\n".join(rows)
    lines = [
        r"\begin{table*}[ht]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{6pt}",
        "",
        r"\begin{tabular}{l" + "c" * len(MODELS) + "}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{" + r"} & \textbf{".join(MODEL_LABELS[m] for m in MODELS) + r"} \\",
        r"\midrule",
        "",
        body,
        "",
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\caption{Performance comparison across " + _models_caption() + r" models ("
        + split
        + r" split). Values are reported as mean $\pm$ standard deviation across seeds. Higher is "
        r"better for accuracy, MCC, F1, recall, and BSS; lower is better for Brier score and MAE. "
        r"BSS is the Brier skill score $1 - \mathrm{BS}/\mathrm{BS}_{\mathrm{ref}}$, with "
        r"$\mathrm{BS}_{\mathrm{ref}} = 1 - \sum_a f_a^2$ the Brier score of the climatological forecast "
        r"(true action frequencies $f_a$ of the trader class); $\mathrm{BSS} > 0$ beats climatology. MAE (\%) is "
        r"the relative error $100 \cdot \sum_t |\hat{y}_t - y_t| / \sum_t |y_t|$ of the closed-loop "
        r"macro rollout against the ABM. Best "
        r"performance within each per-model row is shown in bold.}",
        r"\label{tab:chiarella_all_metrics_" + label_tag + "_" + split + "}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def _abm1_sections(runs, split):
    """Row data for build_abm1_table: one
    (section_title, [(label, values, decimals), ...]) pair per section.
    Classification metrics are used rather than rule-parameter errors, since
    the chartist learner has no interpretable thresholds. Noise is excluded."""
    class_metrics = collect_micro_class_metrics(runs, split=split)
    # BSS = 1 - BS / BS_ref per seed, BS_ref = 1 - sum_a f_a^2 (climatological forecast with the
    # class's true action frequencies on the split), as in collect_trader_type_bss.
    for cls in TRADER_CLASSES:
        class_metrics[cls]["bss"] = []
    for run in runs.values():
        micro = run["micro_rule_metrics"].get(split)
        if not micro:
            continue
        for cls in TRADER_CLASSES:
            stats = micro.get("class_metrics", {}).get(cls)
            if not stats or stats.get("brier") is None:
                continue
            freqs = np.asarray(stats["true_action_frequencies"], dtype=np.float64)
            class_metrics[cls]["bss"].append(1.0 - stats["brier"] / (1.0 - float(np.sum(freqs ** 2))))

    fidelity_rows = [
        (
            f"{cls.capitalize()} -- {label}",
            class_metrics[cls][metric],
            MICRO_CLASS_METRIC_DECIMALS[metric],
        )
        for cls in TRADER_CLASSES
        for metric, label in MICRO_CLASS_METRIC_LABELS.items()
    ]
    sections = [("Micro rule-learner behavioral fidelity (learned vs. true actions)", fidelity_rows)]
    closed_loop_mae = [
        summary["price_mae"]
        for run in runs.values()
        if (summary := run.get("closed_loop_summary"))
        and summary.get("evaluation_split") == split
        and "price_mae" in summary
    ]
    if closed_loop_mae:
        sections.append(("Closed-loop evaluation", [("Closed-loop Price MAE", closed_loop_mae, 4)]))
    return sections


def build_abm1_table(runs, split, label_tag=""):
    """Table of the ABM1 micro rule-learner diagnostics (no per-model comparison)."""
    rows = []
    for title, section_rows in _abm1_sections(runs, split):
        _add_section(
            rows,
            title.replace("vs. true", r"vs.\ true"),
            [scalar_row(label, values, decimals=decimals) for label, values, decimals in section_rows],
            colspan=2,
        )

    body = "\n".join(rows)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{6pt}",
        "",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{Value} \\",
        r"\midrule",
        "",
        body,
        "",
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\caption{ABM1 micro rule-learner diagnostics ("
        + split
        + r" split). Values are reported as mean $\pm$ standard deviation across seeds. Behavioral "
        r"fidelity is measured directly on learned-vs-true buy/hold/sell actions (F1, accuracy, "
        r"recall, TNR, MCC, Brier score, Brier skill score BSS $= 1 - \mathrm{BS}/\mathrm{BS}_{\mathrm{ref}}$ against the climatological forecast $\mathrm{BS}_{\mathrm{ref}} = 1 - \sum_a f_a^2$, and Jensen-Shannon divergence between predicted and true "
        r"action frequencies, all macro-averaged across actions where applicable) rather than "
        r"recovered rule-parameter error, since the chartist rule learner has no interpretable "
        r"threshold parameters to compare against the ABM's own. Noise (unmodeled random behavior) "
        r"is excluded, as in the main table. These quantities describe the micro rule-learner "
        r"directly and have no Pre-trained/Macro-only/M2M comparison.}",
        r"\label{tab:chiarella_abm1_" + label_tag + "_" + split + "}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def build_sf_table(runs, split, label_tag=""):
    """Stylized facts of the macro trajectory: ABM reference and each
    surrogate model; the model closest to the ABM is set in bold."""
    sf = collect_stylized_facts(runs, split)
    rows = [
        stylized_fact_row(label, sf["ABM"][fact], {m: sf[m][fact] for m in MODELS})
        for fact, label in STYLIZED_FACT_LABELS.items()
    ]

    rows_out = []
    _add_section(rows_out, "Stylized facts (macro trajectory)", rows, colspan=len(MODELS) + 2)
    body = "\n".join(rows_out)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{6pt}",
        "",
        r"\begin{tabular}{lc" + "c" * len(MODELS) + "}",
        r"\toprule",
        r"\textbf{Stylized fact} & \textbf{ABM} & \textbf{"
        + r"} & \textbf{".join(MODEL_LABELS[m] for m in MODELS)
        + r"} \\",
        r"\midrule",
        "",
        body,
        "",
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\caption{Classic stylized facts of the macro trajectory ("
        + split
        + r" split): the ABM's own reference value alongside each surrogate model. Values are mean "
        r"$\pm$ standard deviation across seeds; the model closest to the ABM reference in each row "
        r"is shown in bold. Return and squared-return autocorrelations are reported at lags 1, 5, "
        r"and 10 to show how quickly each decays; positive squared-return autocorrelation indicates "
        r"volatility clustering, and volatility clustering decay is how quickly that autocorrelation "
        r"fades from lag 1 to lag 5 (small = slow decay); leverage effect is the correlation between "
        r"a return and the following period's squared return (negative in real markets); positive "
        r"excess kurtosis indicates fat-tailed returns; order flow sign long memory is the lag-1 "
        r"autocorrelation of the sign of aggregate signed demand.}",
        r"\label{tab:chiarella_sf_" + label_tag + "_" + split + "}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--pattern", default="market_[0-9]*")
    parser.add_argument("--outdir", default=None, help="Default: <results_dir>/tables")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--calibration",
        action="store_true",
        help="Add the calibrated ABM1 from runs produced with run_chiarella.py --calibrate_abm1.",
    )
    args = parser.parse_args()
    if args.outdir is None:
        args.outdir = os.path.join(args.results_dir, "tables")
    os.makedirs(args.outdir, exist_ok=True)

    runs = load_runs(args.results_dir, args.pattern)
    if not runs:
        raise SystemExit(f"No results_summary.json found under {args.results_dir}/{args.pattern}/metrics/")
    print(f"Loaded {len(runs)} run(s): {', '.join(runs)}")
    if args.calibration:
        add_calibrated_model(runs)

    header = f"% Aggregated over {len(runs)} seed(s): {', '.join(sorted(runs))}\n% Split: {args.split}\n\n"

    label_tag = _label_tag(args.results_dir)
    table = build_table(runs, args.split, label_tag=label_tag)
    outpath = os.path.join(args.outdir, "Table.tex")
    with open(outpath, "w") as f:
        f.write(header + table + "\n")
    print(f"Saved LaTeX table to {outpath}")

    abm1_table = build_abm1_table(runs, args.split, label_tag=label_tag)
    abm1_outpath = os.path.join(args.outdir, "Table_pretrain.tex")
    with open(abm1_outpath, "w") as f:
        f.write(header + abm1_table + "\n")
    print(f"Saved ABM1 LaTeX table to {abm1_outpath}")

    sf_table = build_sf_table(runs, args.split, label_tag=label_tag)
    sf_outpath = os.path.join(args.outdir, "table_chiarella_SF.tex")
    with open(sf_outpath, "w") as f:
        f.write(header + sf_table + "\n")
    print(f"Saved stylized-facts LaTeX table to {sf_outpath}")


if __name__ == "__main__":
    main()
