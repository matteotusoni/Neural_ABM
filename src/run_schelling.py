import concurrent.futures
import copy
import json
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from ABMs.Schelling.SchellingModel import run_abm
from Schelling.models.initialization import model_initialization
from Schelling.utilities.data_reader import load_micro_runs
from Schelling.utilities.macro import (
    load_macro_data,
    macro_finetune,
    macro_loss_feature_names,
    macro_train_from_scratch,
    predict_macro_dataset,
)
from Schelling.utilities.macro_plots import (
    plot_macro_comparison,
    plot_macro_scatter,
    plot_macro_training,
)
from Schelling.utilities.plots import (
    plot_move_calibration,
    plot_one_step_training,
    plot_rollout_horizon_comparison,
    plot_rollout_horizon_errors,
    plot_weighted_model_comparison,
)
from Schelling.utilities.train import LOSS_WEIGHT_KEYS, train
from Schelling.utilities.utilities import (
    get_args,
    get_device,
    load_state_dict_compat,
    resolve_worker_count,
    rollout_error_by_horizon,
    save_metrics,
    split_runs,
)


def run_simulations(args, extra_params, weighted, desc):
    """Run args.n_run Julia simulations in parallel threads."""
    n_workers = resolve_worker_count(args)
    print(f"{desc} ({args.n_run} runs, {n_workers} workers)")

    def run_one(run):
        params = {
            "T": args.Time - 1,
            "numagents": args.N_agents,
            "griddims": [args.griddim, args.griddim],
            "ngroups": args.ngroups,
            "seed": args.seed * args.n_run + run,
            "run": run,
            **extra_params,
        }
        run_abm(params, weighted=weighted)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(run_one, run) for run in range(args.n_run)]
        for fut in tqdm(concurrent.futures.as_completed(futures), total=args.n_run, desc=desc):
            fut.result()


def load_split(args, data_dir, device, label):
    data = load_micro_runs(data_dir, args.n_run, args.ngroups, device)
    train_set, val_set, eval_set, n_train, n_val = split_runs(data)
    print(f"{label} data shape: {tuple(data.shape)} | train {train_set.shape[0]}, "
          f"val {val_set.shape[0]}, test {eval_set.shape[0]} runs")
    return train_set, val_set, eval_set, n_train, n_val


def train_or_load(path, label, skip, model_template, device, train_fn):
    """Load a cached checkpoint when skip is set, otherwise (or if loading fails) train and save."""
    if skip:
        model = copy.deepcopy(model_template)
        if load_state_dict_compat(model, path, device, label):
            return model, None, None
        print(f"WARNING: {path} not found or incompatible, training {label} anyway")

    model, history, best = train_fn()
    print(f"Best {label} val loss: {best:.6f}")
    torch.save(model.state_dict(), path)
    return model, history, best


def main() -> None:
    args = get_args()
    device = get_device()
    print(f"Using device: {device}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    base = args.base_dir
    models_dir = os.path.join(base, "models")
    plots_rollout_dir = os.path.join(base, "plots", "rollout")
    plots_macro_dir = os.path.join(base, "plots", "macro")
    for folder in (models_dir, plots_rollout_dir, plots_macro_dir):
        os.makedirs(folder, exist_ok=True)

    with open(os.path.join(base, "parameters.json"), "w") as handle:
        json.dump(vars(args), handle, indent=2)

    metrics = {}

    if args.ABM_sim:
        run_simulations(
            args, {"threshold_count": 3, "micro_dir": args.standard_micro_dir},
            weighted=False, desc="Running standard simulations",
        )
        if not args.micro_only:
            run_simulations(
                args,
                {
                    "threshold_weighted": args.threshold_weighted,
                    "alpha": args.alpha,
                    "radius": args.radius,
                    "micro_dir": args.weighted_micro_dir,
                },
                weighted=True, desc="Running weighted simulations",
            )
        print("Finished ABM simulations")

    train_set, val_set, eval_set, n_train, n_val = load_split(
        args, args.standard_micro_dir, device, "Standard micro"
    )
    if not args.micro_only:
        weighted_train_micro, weighted_val_micro, weighted_eval_micro, _, _ = load_split(
            args, args.weighted_micro_dir, device, "Weighted micro"
        )

    model, edge_index, edge_attr, coords = model_initialization(args, device)
    loss_weights = {key: getattr(args, key) for key in LOSS_WEIGHT_KEYS}

    model, history, best_val_loss = train_or_load(
        os.path.join(models_dir, "rollout_model.pt"), "micro model", args.skip_micro, model, device,
        lambda: train(
            train_data=train_set,
            val_data=val_set,
            model=model,
            edge_index=edge_index,
            edge_attr=edge_attr,
            coords=coords,
            loss_weights=loss_weights,
            n_epochs=args.N_epoch,
            lr=args.lr,
            lr_schedule=args.lr_schedule,
            lr_min_factor=args.lr_min_factor,
        ),
    )

    if history is not None:
        plot_one_step_training(history, plots_rollout_dir)
    plot_move_calibration(eval_set, model, edge_index, edge_attr, plots_rollout_dir)

    rollout_errors = rollout_error_by_horizon(
        model, eval_set, edge_index, edge_attr, coords,
        max_horizon=min(args.eval_rollout_steps, eval_set.shape[1] - 1),
    )
    plot_rollout_horizon_errors(rollout_errors, os.path.join(plots_rollout_dir, "ABM1_open_loop_error.png"))

    metrics["micro"] = {
        "best_one_step_val_loss": best_val_loss,
        "open_loop_rollout_error_by_horizon": rollout_errors,
    }

    if args.micro_only:
        save_metrics(metrics, base)
        print(f"\n--micro_only set: skipping weighted/macro stages. Outputs saved under {base}/")
        return

    print("\nBuilding weighted macro summaries from weighted micro CSVs...")
    macro_data, feature_names = load_macro_data(args, device)
    print(f"Weighted macro data shape: {tuple(macro_data.shape)}")
    print(f"Macro features: {feature_names}")

    train_macro = macro_data[:n_train]
    val_macro = macro_data[n_train:n_train + n_val]
    eval_macro = split_runs(macro_data)[2]

    macro_kwargs = dict(
        train_micro=weighted_train_micro,
        train_macro=train_macro,
        val_micro=weighted_val_micro,
        val_macro=val_macro,
        edge_index=edge_index,
        edge_attr=edge_attr,
        coords=coords,
        feature_names=feature_names,
        n_epochs=args.macro_epoch,
        rollout_steps=args.eval_rollout_steps,
        macro_supervision_mode=args.macro_supervision_mode,
    )
    finetuned_model, finetune_history, finetune_best = train_or_load(
        os.path.join(models_dir, "finetuned_model.pt"), "finetuned model", args.skip_finetune, model, device,
        lambda: macro_finetune(model, lr=args.macro_finetune_lr, **macro_kwargs),
    )
    macro_only_model, macro_only_history, macro_only_best = train_or_load(
        os.path.join(models_dir, "macro_only_model.pt"), "macro-only model", args.skip_macro_only, model, device,
        lambda: macro_train_from_scratch(model, lr=args.macro_only_lr, **macro_kwargs),
    )
    models_by_label = {
        "Micro": model,
        "Macro-only": macro_only_model,
        "Micro+Finetune": finetuned_model,
    }

    loss_feature_names = macro_loss_feature_names(feature_names)
    preds_dict = {
        label: predict_macro_dataset(m, weighted_eval_micro, edge_index, edge_attr, loss_feature_names)
        for label, m in models_by_label.items()
    }
    plot_macro_training(finetune_history, macro_only_history, plots_macro_dir)
    plot_macro_comparison(eval_macro, feature_names, preds_dict, plots_macro_dir)
    plot_macro_scatter(eval_macro, feature_names, preds_dict, plots_macro_dir)

    weighted_comparison_dir = os.path.join(plots_rollout_dir, "weighted_comparison")
    weighted_micro_metrics = plot_weighted_model_comparison(
        eval_set=weighted_eval_micro,
        models_by_label=models_by_label,
        edge_index=edge_index,
        edge_attr=edge_attr,
        radius=args.radius,
        alpha=args.alpha,
        threshold_weighted=args.threshold_weighted,
        outdir=weighted_comparison_dir,
    )

    weighted_rollout_horizon = min(args.eval_rollout_steps, weighted_eval_micro.shape[1] - 1)
    rollout_errors_by_model = {
        label: rollout_error_by_horizon(
            models_by_label[label], weighted_eval_micro, edge_index, edge_attr, coords,
            max_horizon=weighted_rollout_horizon,
        )
        for label in ("Micro", "Micro+Finetune", "Macro-only")
    }
    plot_rollout_horizon_comparison(
        rollout_errors_by_model,
        os.path.join(weighted_comparison_dir, "rollout_error_comparison.png"),
    )

    metrics["macro"] = {
        "finetune_best_val_loss": finetune_best,
        "macro_only_best_val_loss": macro_only_best,
    }
    metrics["weighted_rollout_error_by_horizon"] = rollout_errors_by_model
    metrics["weighted_micro_metrics"] = weighted_micro_metrics
    save_metrics(metrics, base)

    print(f"\nDone. All outputs saved under {base}/")


if __name__ == "__main__":
    main()
