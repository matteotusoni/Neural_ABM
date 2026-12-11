import argparse
import os
import re
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import plot_schelling as ps  # noqa: E402

MODEL_ORDER = ps.MODELS


def _fmt_row(values_by_model, decimals=3, lower_is_better=False):
    """Format one metric's values for every model in MODEL_ORDER, wrapping
    the best value(s) in \\textbf{}. Ties are decided on the *rounded*
    (displayed) mean, so values that print identically are all bolded."""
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


def _metric_row_lines(label, values_by_model, lower_is_better=False):
    formatted = _fmt_row(values_by_model, lower_is_better=lower_is_better)
    lines = [f"& {label}"]
    for i, value in enumerate(formatted):
        suffix = " \\\\" if i == len(formatted) - 1 else ""
        lines.append(f"& {value}{suffix}")
    return lines


def _section_header_lines(title):
    return [
        "\\rowcolor{gray!10}",
        f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\",
        "",
    ]


def _macro_mae_label(feature):
    if feature == "move_rate":
        return "Moving rate"
    prefix = "move_rate_group_"
    if feature.startswith(prefix):
        return f"Moving rate (group {feature[len(prefix):]})"
    return feature


MACRO_SECTION_TITLE = "Macro-quantity MAE $\\downarrow$"


def read_macro_section(path):
    """Row lines of the macro-MAE section of an existing all_metrics.tex (between its header and the
    next \\midrule / \\bottomrule), or None. Lets the table be rebuilt when the checkpoints are gone."""
    if not os.path.isfile(path):
        return None
    lines = open(path).read().splitlines()
    header = f"\\multicolumn{{5}}{{l}}{{\\textit{{{MACRO_SECTION_TITLE}}}}} \\\\"
    if header not in lines:
        return None
    body = []
    for line in lines[lines.index(header) + 1:]:
        if line.strip() in ("\\midrule", "\\bottomrule"):
            break
        body.append(line)
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    # rename the row labels to the current wording (e.g. an older "& Move rate (group 2)")
    for i, line in enumerate(body):
        m = re.match(r"^& Move rate(?: \(group (\d+)\))?$", line.strip())
        if m:
            body[i] = "& " + _macro_mae_label("move_rate" + (f"_group_{m.group(1)}" if m.group(1) else ""))
    return body or None


def write_all_metrics_table(micro_data, group_data, groups, macro_mae_data, macro_mae_features, outdir,
                            macro_fallback_lines=None):
    header = " & ".join(f"\\textbf{{{ps.DISPLAY_NAME[m]}}}" for m in MODEL_ORDER)
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Performance comparison across pre-trained, macro-only, and M2M (finetuned) models.",
        "Values are reported as mean $\\pm$ standard deviation. Best performance within each row is shown in bold.}",
        "\\label{tab:all_metrics}",
        "",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\setlength{\\tabcolsep}{6pt}",
        "",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "\\textbf{Category} & \\textbf{Metric} &",
        f"{header} \\\\",
        "\\midrule",
        "",
    ]

    def combined(name):
        return {m: micro_data[m].get(name, []) for m in MODEL_ORDER}

    def by_group(name, group):
        return {m: group_data[m].get(group, {}).get(name, []) for m in MODEL_ORDER}

    def by_macro_feature(feature):
        return {m: macro_mae_data[m].get(feature, []) for m in MODEL_ORDER}

    sections = []

    combined_rows = [
        ("F1", combined("total_f1"), False),
        ("Accuracy", combined("accuracy"), False),
        ("Balanced accuracy", combined("balanced_accuracy"), False),
        ("TNR", combined("tnr"), False),
        ("Brier $\\downarrow$", combined("brier"), True),
        ("BSS $\\uparrow$", combined("bss"), False),
    ]
    mcc_values = combined("mcc")
    if any(mcc_values.values()):
        combined_rows.append(("MCC $\\uparrow$", mcc_values, False))
    sections.append(("Combined classification", combined_rows))

    if groups:
        group_rows = []
        for g in groups:
            group_rows.append((f"Group {g} F1", by_group("total_f1", g), False))
            group_rows.append((f"Group {g} Balanced accuracy", by_group("balanced_accuracy", g), False))
            group_rows.append((f"Group {g} TNR", by_group("tnr", g), False))
            group_rows.append((f"Group {g} Accuracy", by_group("accuracy", g), False))

        sections.append(("Per-group classification", group_rows))

    if macro_mae_features:
        sections.append((
            MACRO_SECTION_TITLE,
            [(_macro_mae_label(f), by_macro_feature(f), True) for f in macro_mae_features],
        ))
    elif macro_fallback_lines:
        sections.append((MACRO_SECTION_TITLE, macro_fallback_lines))

    for section_idx, (title, rows) in enumerate(sections):
        if section_idx > 0:
            lines.append("\\midrule")
            lines.append("")
        lines.extend(_section_header_lines(title))
        verbatim = bool(rows) and isinstance(rows[0], str)  # lines reused from the previous table
        for row_idx, row in enumerate([] if verbatim else rows):
            label, values, lower_is_better = row
            if row_idx > 0:
                lines.append("")
            lines.extend(_metric_row_lines(label, values, lower_is_better=lower_is_better))
        if verbatim:
            lines.extend(rows)
        lines.append("")

    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]

    outpath = os.path.join(outdir, "all_metrics.tex")
    ps.ensure_dir(outpath)
    with open(outpath, "w") as f:
        f.write("\n".join(lines) + "\n")
    return outpath


# Parameter -> (category, description) for the init-params table.
PARAM_INFO = {
    "base_dir": ("Run setup",
                 "root output directory for this run; models, plots and generated CSVs are all written under it."),
    "seed": ("Run setup",
             "random seed for PyTorch and for the ABM simulations (simulation $i$ uses seed $\\cdot$ n\\_run $+\\,i$)."),
    "n_run": ("Run setup",
              "number of independent ABM simulations (episodes) generated for the micro/macro datasets."),
    "n_workers": ("Run setup",
                  "number of parallel threads launching the ABM simulations (0 = one per CPU core)."),
    "N_agents": ("Schelling ABM simulation",
                 "number of agents placed on the grid at the start of each simulation."),
    "griddim": ("Schelling ABM simulation",
                "side length of the square grid; the ABM runs on a griddim$\\times$griddim lattice."),
    "Time": ("Schelling ABM simulation",
             "number of time steps simulated in each ABM run."),
    "ngroups": ("Schelling ABM simulation",
                "number of distinct agent groups (types) in the segregation model."),
    "ABM_sim": ("Schelling ABM simulation",
                "if set, (re)generate ABM simulation data before training instead of reusing existing CSVs."),
    "threshold_weighted": ("Weighted ABM (macro supervision)",
                           "minimum weighted same-group score an agent needs to be considered happy in the weighted Schelling variant."),
    "alpha": ("Weighted ABM (macro supervision)",
              "exponent of the distance kernel used to weight neighbors, $w = 1/d^{\\alpha}$."),
    "radius": ("Weighted ABM (macro supervision)",
               "neighborhood radius (in grid cells) considered when computing an agent's weighted happiness."),
    "hidden_dim": ("GNN architecture",
                   "hidden dimension of the graph neural network used to model agent transitions."),
    "lr": ("Micro (one-step) training",
           "learning rate used when pretraining the GNN on standard (unweighted) Schelling micro data."),
    "N_epoch": ("Micro (one-step) training",
                "number of training epochs for the micro-level pretraining stage."),
    "lambda_state": ("Loss weights",
                      "weight of the state-reconstruction loss (predicted vs.\\ true next occupancy/group state)."),
    "lambda_move": ("Loss weights",
                     "weight of the move-supervision loss (predicted vs.\\ true binary move/stay decision)."),
    "lambda_capacity": ("Loss weights",
                         "weight of the capacity-constraint loss, penalizing predicted cell occupancy above physical capacity."),
    "lambda_mass": ("Loss weights",
                     "weight of the global mass-conservation loss, penalizing a predicted change in the total number of agents."),
    "lambda_group_mass": ("Loss weights",
                           "weight of the per-group mass-conservation loss, penalizing a predicted change in the number of agents of each group."),
    "lambda_consistency": ("Loss weights",
                            "weight of the consistency loss, penalizing a mismatch between predicted total occupancy and the sum of predicted per-group occupancies."),
    "eval_rollout_steps": ("Evaluation \\& macro-level training",
                            "number of autoregressive rollout steps used to evaluate the trained models and as the supervision horizon for macro training."),
    "macro_epoch": ("Evaluation \\& macro-level training",
                     "number of training epochs for the macro-level stages (fine-tuning and macro-only training)."),
    "macro_only_lr": ("Evaluation \\& macro-level training",
                       "learning rate for the macro-only baseline, trained from a random initialization directly on macro supervision."),
    "macro_finetune_lr": ("Evaluation \\& macro-level training",
                           "learning rate used to fine-tune the micro-pretrained model on macro (weighted) supervision."),
    "macro_supervision_mode": ("Evaluation \\& macro-level training",
                                "whether macro training supervises every rolled-out time step (\\texttt{trajectory}) or only the final one (\\texttt{final})."),
}

CATEGORY_ORDER = [
    "Run setup",
    "Schelling ABM simulation",
    "Weighted ABM (macro supervision)",
    "GNN architecture",
    "Micro (one-step) training",
    "Loss weights",
    "Evaluation \\& macro-level training",
]

FLAG_RE = re.compile(r"^--([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$")


def parse_launcher(path):
    """Extract the (name, raw_value_or_None) flags actually passed to
    src/run_schelling.py by the given launcher script, stopping at the first blank or
    commented-out line (the launcher scripts keep disabled flags below the
    active ones, each commented out with a leading '#')."""
    with open(path) as f:
        lines = f.readlines()

    start = None
    for i, line in enumerate(lines):
        if re.search(r"^\s*python3\s+\S*run_schelling\.py", line):
            start = i
            break
    if start is None:
        raise SystemExit(f"Could not find a 'python3 .../run_schelling.py' invocation in {path}")

    flags = []
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            break
        if stripped.endswith("\\"):
            stripped = stripped[:-1].strip()
        m = FLAG_RE.match(stripped)
        if not m:
            break
        name, value = m.group(1), m.group(2)
        flags.append((name, value.strip() if value else None))
    return flags


def escape_tex(s):
    return s.replace("_", "\\_")


def resolve_value(name, raw_value):
    if raw_value is None:
        return "\\texttt{true}"
    has_seed_var = "${SEED}" in raw_value or "$SEED" in raw_value
    v = raw_value.replace("${SEED}", "s").replace("$SEED", "s")
    v = escape_tex(v)
    v = f"\\textit{{{v}}}" if name == "seed" else f"\\texttt{{{v}}}"
    if has_seed_var:
        v += "\\textsuperscript{*}"
    return v


def group_flags(flags):
    grouped = {cat: [] for cat in CATEGORY_ORDER}
    unknown = []
    for name, raw in flags:
        info = PARAM_INFO.get(name)
        value = resolve_value(name, raw)
        if info is None:
            unknown.append((name, value))
            continue
        category, _ = info
        grouped[category].append((name, value))
    return grouped, unknown


def build_caption(script_name, flags):
    parts = [
        f"Initialization parameters used by \\texttt{{{escape_tex(script_name)}}} to launch the Schelling "
        "GNN--ABM experiment."
    ]
    for name, _ in flags:
        info = PARAM_INFO.get(name)
        if info is None:
            continue
        _, desc = info
        parts.append(f"\\textbf{{\\texttt{{{escape_tex(name)}}}}}: {desc}")
    if any(("${SEED}" in (raw or "")) or ("$SEED" in (raw or "")) for _, raw in flags):
        parts.append(
            f"\\textsuperscript{{*}}$s$ is the seed of each repetition; \\texttt{{{escape_tex(script_name)}}} "
            "loops over the seeds and writes each run to its own results directory."
        )
    return " ".join(parts)


def write_init_params_table(flags, script_name, outpath):
    grouped, unknown = group_flags(flags)
    caption = build_caption(script_name, flags)
    label = f"tab:init_params_{os.path.splitext(script_name)[0]}"

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "",
        "\\renewcommand{\\arraystretch}{1.12}",
        "\\setlength{\\tabcolsep}{6pt}",
        "",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "\\textbf{Parameter} & \\textbf{Value} \\\\",
    ]

    for cat in CATEGORY_ORDER:
        rows = grouped.get(cat, [])
        if not rows:
            continue
        lines.append("\\midrule")
        lines.append("\\rowcolor{gray!10}")
        lines.append(f"\\multicolumn{{2}}{{l}}{{\\textit{{{cat}}}}} \\\\")
        for name, value in rows:
            lines.append(f"\\texttt{{{escape_tex(name)}}} & {value} \\\\")

    if unknown:
        lines.append("\\midrule")
        lines.append("\\rowcolor{gray!10}")
        lines.append("\\multicolumn{2}{l}{\\textit{Other}} \\\\")
        for name, value in unknown:
            lines.append(f"\\texttt{{{escape_tex(name)}}} & {value} \\\\")

    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]

    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    with open(outpath, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument(
        "--pattern", default="schelling*,ablation_*",
        help="Comma-separated list of glob patterns, matched under --results_dir.",
    )
    parser.add_argument(
        "--outdir", default=None,
        help="Defaults to --results_dir. The table is saved under <outdir>/tables.",
    )
    parser.add_argument("--lr_sweep", action="store_true", help="Summarize learning-rate sweep runs.")
    ps.add_checkpoint_args(parser)
    parser.add_argument(
        "--skip_macro_mae", action="store_true",
        help="Skip the macro-quantity MAE section (this reloads every run's trained checkpoints).",
    )
    parser.add_argument(
        "--launcher", nargs="+", default=[],
        help="Launcher script(s) (e.g. run_schelling_small.sh) whose src/run_schelling.py flags are "
             "rendered as an initialization-parameters table, one per script.",
    )
    parser.add_argument(
        "--skip_metrics", action="store_true",
        help="Skip the all_metrics table (e.g. to only render --launcher tables).",
    )
    args = parser.parse_args()

    if args.lr_sweep:
        from Schelling.utilities.lr_sweep_report import write_lr_sweep_report

        write_lr_sweep_report(args)
        return

    outdir = os.path.join(args.outdir or args.results_dir, "tables")

    for script in args.launcher:
        flags = parse_launcher(script)
        if not flags:
            raise SystemExit(f"No --flags found in the python3 .../run_schelling.py invocation of {script}")
        script_name = os.path.basename(script)
        outpath = os.path.join(outdir, f"{os.path.splitext(script_name)[0]}_init_params.tex")
        write_init_params_table(flags, script_name, outpath)
        print(f"Saved init-params table ({len(flags)} parameters from {script}) to {outpath}")

    if args.skip_metrics:
        return

    runs = ps.load_runs(args.results_dir, args.pattern)
    if not runs:
        raise SystemExit(f"No metrics.json found under {args.results_dir}/{args.pattern}/")
    print(f"Loaded {len(runs)} run(s): {', '.join(runs)}")

    micro_data = ps.collect_micro_metrics(runs)
    if all(name.startswith("ablation_") for name in runs):
        from Schelling.utilities.ablation_report import mcc

        for model, entry in ps._micro_metric_entries(runs):
            micro_data[model].setdefault("mcc", []).append(mcc(entry))
    group_data, groups = ps.collect_group_metrics(runs)

    macro_mae_data, macro_mae_features = {model: {} for model in MODEL_ORDER}, []
    if not args.skip_macro_mae:
        macro_mae_data, _, _, macro_mae_features = ps.collect_macro_results(args)
        if not macro_mae_features:
            print(
                "No per-run models/ + output/data_weighted/ + output/macro_weighted/ found under "
                f"{args.results_dir}/{args.pattern}/ -- skipping macro-quantity MAE section."
            )

    macro_fallback = None
    if not macro_mae_features and not args.skip_macro_mae:
        macro_fallback = read_macro_section(os.path.join(outdir, "all_metrics.tex"))
        if macro_fallback:
            print("Reusing the macro-quantity MAE section of the existing all_metrics.tex.")

    outpath = write_all_metrics_table(
        micro_data, group_data, groups, macro_mae_data, macro_mae_features, outdir,
        macro_fallback_lines=macro_fallback,
    )
    print(f"Saved combined metrics table to {outpath}")


if __name__ == "__main__":
    main()
