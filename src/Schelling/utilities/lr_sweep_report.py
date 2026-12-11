import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch

import plot_schelling as ps  # noqa: E402
from Schelling.models.graph import build_grid_coords  # noqa: E402
from Schelling.utilities.macro import (  # noqa: E402
    macro_loss_feature_indices,
    macro_loss_feature_names,
    predict_macro_dataset,
    predict_macro_rollout,
    read_macro_runs,
)

SWEPT = {"ft": "Micro+Finetune", "mo": "Macro-only"}
VAL_KEY = {"Micro+Finetune": "finetune_best_val_loss", "Macro-only": "macro_only_best_val_loss"}
METRICS = ["macro_val", "auto_mae", "tf_mae", "bal_acc", "f1", "brier"]
LABELS = {
    "macro_val": "Macro val loss",
    "auto_mae": "Macro MAE (own rollout)",
    "tf_mae": "Move-rate MAE (true states)",
    "bal_acc": "Balanced acc.",
    "f1": "F1",
    "brier": "Brier",
}
HIGHER_IS_BETTER = {"bal_acc", "f1"}


def micro_entry(metrics, label):
    for entry in metrics["weighted_micro_metrics"]:
        if entry["model"] == label:
            bucket = {name: [] for name in ps.MICRO_METRIC_NAMES}
            ps._fill_micro_metric_entry(bucket, entry)
            return {"bal_acc": bucket["balanced_accuracy"][0], "f1": bucket["total_f1"][0], "brier": bucket["brier"][0]}
    raise KeyError(label)


def macro_maes(macro, names, eval_micro, edge_index, edge_attr, model):
    loss_features = macro_loss_feature_names(names)
    target = macro[:, :, macro_loss_feature_indices(names)]
    griddim = int(round(eval_micro.shape[2] ** 0.5))
    coords = build_grid_coords(griddim, griddim, device=eval_micro.device, normalize=True)
    with torch.no_grad():
        auto = torch.stack([
            predict_macro_rollout(model, eval_micro[r, 0], edge_index, edge_attr, coords, loss_features,
                                  target.shape[1])
            for r in range(target.shape[0])
        ])
        tf = predict_macro_dataset(model, eval_micro, edge_index, edge_attr, loss_features)
    return (auto - target).abs().mean().item(), (tf - target).abs().mean().item()


def collect(out_root, model_args):
    rows = []
    for config_dir in sorted(glob.glob(os.path.join(out_root, "*_lr*"))):
        match = re.fullmatch(r"(ft|mo)_lr(.+)", os.path.basename(config_dir))
        if not match:
            continue
        kind, lr = match.group(1), float(match.group(2))
        model_args.results_dir, model_args.pattern = config_dir, "schelling_small_*"
        for run_dir, eval_micro, edge_index, edge_attr, run_ids in ps._iter_eval_runs(model_args, "data_weighted"):
            metrics_path = os.path.join(run_dir, "metrics.json")
            if not os.path.exists(metrics_path):
                continue
            metrics = json.load(open(metrics_path))
            seed = int(run_dir.rsplit("_", 1)[-1])
            wanted = [SWEPT[kind]] + (["Micro"] if kind == "ft" else [])
            macro_dir = os.path.join(run_dir, "output", "macro_weighted")
            macro, names = read_macro_runs(macro_dir, run_ids, model_args.device)
            for label, model in ps._iter_models(run_dir, model_args, labels=wanted):
                auto_mae, tf_mae = macro_maes(macro, names, eval_micro, edge_index, edge_attr, model)
                row = {"model": ps.DISPLAY_NAME[label], "lr": lr if label != "Micro" else np.nan, "seed": seed,
                       "macro_val": metrics["macro"][VAL_KEY[label]] if label in VAL_KEY else np.nan,
                       "auto_mae": auto_mae, "tf_mae": tf_mae, **micro_entry(metrics, label)}
                rows.append(row)
            print(f"{os.path.basename(config_dir)}/{os.path.basename(run_dir)}", flush=True)
    df = pd.DataFrame(rows)
    # Pre-trained is evaluated once per ft config; keep one copy per seed.
    pre = df[df.model == "Pre-trained"].drop_duplicates("seed")
    return pd.concat([df[df.model != "Pre-trained"], pre], ignore_index=True)


def summarize(df):
    rows = []
    for (model, lr), group in df.groupby(["model", "lr"], dropna=False):
        row = {"model": model, "lr": lr, "n_seeds": len(group)}
        for m in METRICS:
            row[m] = group[m].mean()
            row[m + "_std"] = group[m].std(ddof=0)
        rows.append(row)
    summary = pd.DataFrame(rows)

    # Each model at the lr with the lowest mean macro validation loss (no micro information used).
    selected = []
    for model in ("Neural ABM", "Macro-only"):
        sub = summary[summary.model == model]
        if sub.empty:
            continue
        best = sub.loc[sub.macro_val.idxmin()].copy()
        best["model"] = f"{model} (lr by macro val)"
        selected.append(best)
    return summary, pd.DataFrame(selected)


def fmt(row, m):
    if pd.isna(row[m]):
        return "--"
    return f"{row[m]:.3f} $\\pm$ {row[m + '_std']:.3f}" if m != "macro_val" else f"{row[m]:.4f}"


def write_tex(summary, selected, path):
    cols = METRICS
    lines = [
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Learning-rate sweep of the macro stage (small Schelling, test split, mean $\\pm$ std over seeds). "
        "Macro MAE (own rollout) measures the fit to the aggregates; the remaining columns measure the recovered "
        "micro mechanism on the true states.}",
        "\\label{tab:lr_sweep}", "\\small",
        "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
        "\\textbf{Model} & \\textbf{lr} & " + " & ".join(f"\\textbf{{{LABELS[m]}}}" for m in cols) + " \\\\",
        "\\midrule",
    ]
    order = {"Pre-trained": 0, "Neural ABM": 1, "Macro-only": 2}
    summary = summary.assign(_o=summary.model.map(order)).sort_values(["_o", "lr"])
    previous = None
    for _, row in summary.iterrows():
        if previous is not None and row.model != previous:
            lines.append("\\midrule")
        previous = row.model
        lr = "--" if pd.isna(row.lr) else f"{row.lr:g}"
        lines.append(f"{row.model} & {lr} & " + " & ".join(fmt(row, m) for m in cols) + " \\\\")
    lines.append("\\midrule")
    for _, row in selected.iterrows():
        lines.append(f"{row.model} & {row.lr:g} & " + " & ".join(fmt(row, m) for m in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_lr_sweep_report(args):
    df = collect(args.results_dir, args)
    summary, selected = summarize(df)
    outdir = os.path.join(args.outdir or args.results_dir, "tables")
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "lr_sweep_per_seed.csv"), index=False)
    pd.concat([summary, selected]).to_csv(os.path.join(outdir, "lr_sweep.csv"), index=False)
    write_tex(summary, selected, os.path.join(outdir, "lr_sweep.tex"))

    pd.set_option("display.width", 200)
    show = ["model", "lr", "n_seeds"] + METRICS
    print(pd.concat([summary, selected])[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved {outdir}/lr_sweep.csv, lr_sweep_per_seed.csv, lr_sweep.tex")
