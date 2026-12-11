"""Aggregate results/predator_prey*/metrics.json across seeds (same source
data as plot_predatorprey.py) and render a LaTeX table comparing the three
trained models: Pre-trained (Micro), Macro-only and Finetuned
(Micro+Finetune), on the predator behaviour only (ABM2):
  - pred_move direction Brier score, when available;
  - hunting KL(ABM || model);
plus a macro block with the MAE (one-step prediction vs ABM, on the held-out
eval split) of every quantity the macro loss is trained on:
  - prey_count (weighted_population_counts_mae; for runs made before it was
    stored, those runs are skipped);
  - prey_eaten (weighted_event_counts_mae).
predator_count and pred_births are also in the loss but left out here: they
are constant in ABM2 (no predator births/deaths), so their MAE is always 0.

Prey are left out since they random walk in both ABMs.

Values are reported as mean +/- std across seeds (predator_prey_* run
directories); the best value in each row is in bold (ties after rounding
are all in bold).

Usage:
    python3 src/plots/table_predatorprey.py [--results_dir results] [--pattern "predator_prey*"] [--outdir results]
    (the table is saved under <outdir>/tables, i.e. results/tables by default)
"""
import argparse
import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import plot_predatorprey as pp  # data loading

# display order and labels (keys are the pp.MODELS keys)
MODEL_ORDER = ["Micro", "Macro-only", "Micro+Finetune"]
MODEL_LABELS = {
    "Micro": "Pre-trained",
    "Macro-only": "Macro-only",
    "Micro+Finetune": "Finetuned",
}


def _ensure_dir(outpath):
    folder = os.path.dirname(outpath)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _fmt_row(values_by_model, decimals=3, lower_is_better=False):
    """Format one metric for every model in MODEL_ORDER, with the best value(s) in
    \\textbf{}. Ties are checked on the rounded mean.
    """
    formatted = {}
    means = {}
    for model in MODEL_ORDER:
        arr = np.asarray(values_by_model.get(model, []), dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            formatted[model] = "--"
            means[model] = None
        elif arr.size == 1:
            formatted[model] = f"{arr[0]:.{decimals}f}"
            means[model] = round(float(arr[0]), decimals)
        else:
            formatted[model] = f"{arr.mean():.{decimals}f} $\\pm$ {arr.std():.{decimals}f}"
            means[model] = round(float(arr.mean()), decimals)

    valid_means = [m for m in means.values() if m is not None]
    best = (min(valid_means) if lower_is_better else max(valid_means)) if valid_means else None

    out = []
    for model in MODEL_ORDER:
        text = formatted[model]
        if best is not None and means[model] == best:
            text = f"\\textbf{{{text}}}"
        out.append(text)
    return out


# Quantities in the macro loss (_macro_finetune_loop in
# Predator_Prey/utilities/macro.py). predator_count and pred_births are left
# out: with pred_reproduce=0 and no starvation their MAE is always 0.
MACRO_MAE_ROWS = [
    ("Prey count MAE $\\downarrow$", "weighted_population_counts_mae", "prey_count"),
    ("Prey eaten MAE $\\downarrow$", "weighted_event_counts_mae", "prey_eaten"),
]


def write_predator_table(direction_data, hunting_distribution_data, outdir, filename="predatorprey_all_metrics.tex",
                         macro_rows=()):
    rows = [
        (
            "Hunting KL(ABM $\\Vert$ model) $\\downarrow$",
            {m: hunting_distribution_data.get(m, {}).get("kl_model_from_abm", []) for m in MODEL_ORDER},
        ),
    ]
    brier_scores = {
        model: direction_data.get(model, {}).get("pred_move", {}).get("brier", []) for model in MODEL_ORDER
    }
    if any(brier_scores.values()):
        rows.insert(0, ("Direction Brier score $\\downarrow$", brier_scores))
    n_cols = len(MODEL_ORDER) + 1

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Predator behaviour and macro-level accuracy of the pretrained, macro-only, and finetuned predator-prey models, "
        "evaluated on the same held-out ABM2 (weighted) data.",
        "Values are reported as mean $\\pm$ standard deviation across seeds. Best performance within each row is shown in bold.}",
        "\\label{tab:predatorprey_all_metrics}",
        "",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\setlength{\\tabcolsep}{6pt}",
        "",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "\\textbf{Metric} & "
        + " & ".join(f"\\textbf{{{MODEL_LABELS[m]}}}" for m in MODEL_ORDER)
        + " \\\\",
        "\\midrule",
    ]
    if macro_rows:
        lines.append(f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{Micro (predator)}}}} \\\\")
    for label, values in rows:
        lines.append(f"{label} & " + " & ".join(_fmt_row(values, lower_is_better=True)) + " \\\\")
    if macro_rows:
        lines += ["\\midrule", f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{Macro}}}} \\\\"]
        for label, values in macro_rows:
            lines.append(f"{label} & " + " & ".join(_fmt_row(values, lower_is_better=True)) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]

    outpath = os.path.join(outdir, filename)
    _ensure_dir(outpath)
    with open(outpath, "w") as f:
        f.write("\n".join(lines) + "\n")
    return outpath


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--pattern", default="predator_prey*")
    parser.add_argument(
        "--outdir", default=None,
        help="Defaults to --results_dir. The table is saved under <outdir>/tables.",
    )
    parser.add_argument(
        "--suffix", default="",
        help="Appended to the output filename (before .tex), e.g. '_alpha1' to keep multiple "
             "runs (different --pattern) from overwriting each other's table.",
    )
    args = parser.parse_args()

    outdir = os.path.join(args.outdir or args.results_dir, "tables")

    runs = pp.load_runs(args.results_dir, args.pattern)
    if not runs:
        raise SystemExit(f"No metrics.json found under {args.results_dir}/{args.pattern}/")
    print(f"Loaded {len(runs)} run(s): {', '.join(runs)}")

    outpath = write_predator_table(
        pp.collect_weighted_direction_metrics(runs),
        pp.collect_weighted_hunting_distribution(runs),
        outdir,
        filename=f"predatorprey_all_metrics{args.suffix}.tex",
        macro_rows=[(label, pp.collect_mae(runs, key, feat)) for label, key, feat in MACRO_MAE_ROWS],
    )
    print(f"Saved predator metrics table to {outpath}")


if __name__ == "__main__":
    main()
