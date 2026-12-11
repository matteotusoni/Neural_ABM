"""
Predator-Prey ABM experiment pipeline.

Historical ABM1 micro data for pretraining, ABM2 (weighted) micro/macro data
for fine-tuning and evaluation. Outputs go under --base_dir (default:
results/predator_prey).
"""
import concurrent.futures
import copy
import json
import os
import random
from functools import partial

import numpy as np
import torch

from ABMs.Predator_prey.PredatorPreyModel import simulate_batch
from Predator_Prey.models.initialization import model_initialization
from Predator_Prey.utilities.data_reader import data_reader, load_move_events
from Predator_Prey.utilities.direction import direction_metrics, hunting_kl_metric
from Predator_Prey.utilities.macro import (
    EVENT_FEATURE_NAMES,
    event_counts_from_micro_data,
    load_macro_data,
    macro_finetune,
    macro_train_from_scratch,
    predict_event_counts_dataset,
    predict_macro_dataset,
)
from Predator_Prey.utilities.macro_plots import plot_macro_training
from Predator_Prey.utilities.train import train
from Predator_Prey.utilities.utilities import error, get_args, get_device


def check_model_assumptions(args):
    """PredatorPreyGNN has no starvation death and no predator births, so the ABM
    must not produce them either.
    """
    if args.pred_reproduce != 0.0:
        error(f"--pred_reproduce must be 0 (got {args.pred_reproduce}): the GNN has no predator-birth stage")
    # hunger rises by at most 1 per step, so it never exceeds --Time
    if args.hunger_death_threshold < args.Time:
        error(
            f"--hunger_death_threshold must be >= --Time (got {args.hunger_death_threshold} < {args.Time}): "
            "the GNN has no starvation-death stage"
        )


def run_simulations(args):
    workers = min(max(args.n_workers, 1), args.n_run, os.cpu_count() or 1)
    # Reserve a disjoint range of trajectory seeds for each experiment seed.
    seed_offset = args.seed * args.n_run
    batch_params = {
        "T": args.Time,
        "griddims": [args.griddim, args.griddim],
        "n_prey": args.n_prey,
        "n_predators": args.n_predators,
        "prey_reproduce": args.prey_reproduce,
        "pred_reproduce": args.pred_reproduce,
        "hunger_death_threshold": args.hunger_death_threshold,
    }
    models = [(
        "PredatorPreyModel.jl", args.standard_micro_dir,
        {"hunting_radius": args.hunting_radius},
    )]
    if not args.micro_only:
        models.append((
            "PredatorPreyModel_weighted.jl", args.weighted_micro_dir,
            {"radius": args.radius, "alpha": args.alpha},
        ))

    for model, directory, options in models:
        print(f"Generating {args.n_run} trajectories with {model} ({workers} workers)")
        run_batch = partial(
            simulate_batch, model, dict(batch_params, micro_dir=directory, **options),
            seed_offset=seed_offset,
        )
        if workers == 1:
            run_batch(range(args.n_run))
        else:
            batches = (range(worker, args.n_run, workers) for worker in range(workers))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(run_batch, batches):
                    pass


def split_runs(data):
    """80/10/10 split: train, val (best-epoch selection), test (reported metrics)."""
    n_runs = len(data)
    n_train = int(n_runs * 0.8)
    n_val = int((n_runs - n_train) * 0.5)

    train_set = data[:n_train]
    val_set = data[n_train:n_train + n_val]
    test_set = data[n_train + n_val:]
    if val_set.shape[0] == 0 or test_set.shape[0] == 0:
        raise ValueError(f"{n_runs} runs is too few for a non-empty val and test split")
    return train_set, val_set, test_set, n_train, n_val


def split_list_runs(items, n_train, n_val):
    """Same split as split_runs, for a plain list of per-run objects (e.g.
    move-event DataFrames) that can't live in a stacked tensor."""
    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


def _save_metrics(metrics, base):
    outpath = os.path.join(base, "metrics.json")
    with open(outpath, "w") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"Saved metrics to {outpath}")


def load_state_dict_compat(model, path, device, label):
    if not os.path.exists(path):
        return False
    try:
        state_dict = torch.load(path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded {label} from {path}")
        return True
    except RuntimeError as exc:
        print(f"WARNING: incompatible checkpoint for {label} at {path}: {exc}")
        return False


def main() -> None:
    args = get_args()
    check_model_assumptions(args)
    device = torch.device("cpu") if args.device == "cpu" else get_device()
    print(f"Using device: {device}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    base = args.base_dir
    models_dir = os.path.join(base, "models")
    plots_macro_dir = os.path.join(base, "plots", "macro")

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_macro_dir, exist_ok=True)

    metrics = {"evaluation_split": "test"}

    # ------------------------------------------------------------------
    # 1. ABM simulation (optional): ABM1 (standard) for micro pretraining,
    #    ABM2 (weighted) for macro fine-tuning + evaluation.
    # ------------------------------------------------------------------
    if args.ABM_sim:
        run_simulations(args)

    # ------------------------------------------------------------------
    # 2. Load standard (ABM1) micro data & split
    # ------------------------------------------------------------------
    standard_micro = torch.stack(
        [data_reader(args, device, run, data_dir=args.standard_micro_dir) for run in range(args.n_run)],
        dim=0,
    )
    print(f"Loaded standard micro data shape: {tuple(standard_micro.shape)}")

    train_set, val_set, eval_set, n_train, n_val = split_runs(standard_micro)
    train_set, val_set, eval_set = (t.to(device) for t in (train_set, val_set, eval_set))

    print(f"Standard train set shape: {tuple(train_set.shape)}")
    print(f"Standard val set shape:   {tuple(val_set.shape)}")
    print(f"Standard test set shape:  {tuple(eval_set.shape)}")

    if not args.micro_only:
        weighted_micro = torch.stack(
            [data_reader(args, device, run, data_dir=args.weighted_micro_dir) for run in range(args.n_run)],
            dim=0,
        )
        print(f"Loaded weighted micro data shape: {tuple(weighted_micro.shape)}")

        weighted_train_micro, weighted_val_micro, weighted_eval_micro, _, _ = split_runs(weighted_micro)
        weighted_train_micro, weighted_val_micro, weighted_eval_micro = (
            t.to(device) for t in (weighted_train_micro, weighted_val_micro, weighted_eval_micro)
        )

        weighted_moves = [load_move_events(args, run, data_dir=args.weighted_micro_dir) for run in range(args.n_run)]
        _, _, weighted_eval_moves = split_list_runs(weighted_moves, n_train, n_val)

    # ------------------------------------------------------------------
    # 3. Micro training (5-stage composed model) or load from disk
    # ------------------------------------------------------------------
    model, edge_index, edge_attr, neighbors, coords = model_initialization(args, device)
    micro_model_path = os.path.join(models_dir, "rollout_model.pt")

    if args.skip_micro:
        if load_state_dict_compat(model, micro_model_path, device, "micro model"):
            print(f"Using cached micro model from {micro_model_path}")
        else:
            print(f"WARNING: {micro_model_path} not found or incompatible, training from scratch")
            args.skip_micro = False

    if not args.skip_micro:
        model, _, best_val_loss = train(
            train_data=train_set,
            val_data=val_set,
            model=model,
            edge_index=edge_index,
            edge_attr=edge_attr,
            neighbors=neighbors,
            n_epochs=args.N_epoch,
            lr=args.lr,
            batch_size=16,
            lambda_state=args.lambda_state,
            lambda_move=args.lambda_move,
            lambda_capacity=args.lambda_capacity,
            lr_schedule=args.lr_schedule,
            lr_min_factor=args.lr_min_factor,
        )
        print(f"Best one-step val loss: {best_val_loss:.6f}")
        torch.save(model.state_dict(), micro_model_path)

    if args.micro_only:
        print(f"\n--micro_only set: skipping weighted/macro stages. Model saved under {models_dir}/")
        return

    # ------------------------------------------------------------------
    # 5. Build/load weighted (ABM2) macro data
    # ------------------------------------------------------------------
    print("\nBuilding weighted macro (population-count) data from ABM2 micro CSVs...")
    macro_data, feature_names = load_macro_data(args, device, args.weighted_micro_dir, args.n_run)
    print(f"Weighted macro data shape: {tuple(macro_data.shape)}")
    print(f"Macro features: {feature_names}")

    train_macro = macro_data[:n_train].to(device)
    val_macro = macro_data[n_train:n_train + n_val].to(device)
    eval_macro = split_runs(macro_data)[2].to(device)

    # ------------------------------------------------------------------
    # 6. Macro fine-tune the micro-pretrained model (or load from disk)
    # ------------------------------------------------------------------
    finetune_history = {"train_loss": [], "val_loss": []}
    finetune_best = None
    finetuned_model_path = os.path.join(models_dir, "finetuned_model.pt")

    if args.skip_finetune:
        finetuned_model = copy.deepcopy(model)
        if load_state_dict_compat(finetuned_model, finetuned_model_path, device, "finetuned model"):
            print(f"Using cached finetuned model from {finetuned_model_path}")
        else:
            print(f"WARNING: {finetuned_model_path} not found or incompatible, training anyway")
            args.skip_finetune = False

    if not args.skip_finetune:
        finetuned_model, finetune_history, finetune_best = macro_finetune(
            model=model,
            train_micro=weighted_train_micro,
            train_macro=train_macro,
            val_micro=weighted_val_micro,
            val_macro=val_macro,
            edge_index=edge_index,
            edge_attr=edge_attr,
            neighbors=neighbors,
            n_epochs=args.macro_epoch,
            lr=args.macro_finetune_lr,
            rollout_steps=args.eval_rollout_steps,
            deterministic_rollout=args.deterministic_rollout,
        )
        print(f"Best macro finetune val loss: {finetune_best:.6f}")
        torch.save(finetuned_model.state_dict(), finetuned_model_path)

    # ------------------------------------------------------------------
    # 7. Train macro-only model from scratch (or load from disk)
    # ------------------------------------------------------------------
    macro_only_history = {"train_loss": [], "val_loss": []}
    macro_only_best = None
    macro_only_model_path = os.path.join(models_dir, "macro_only_model.pt")

    if args.skip_macro_only:
        macro_only_model = copy.deepcopy(model)
        if load_state_dict_compat(macro_only_model, macro_only_model_path, device, "macro-only model"):
            print(f"Using cached macro-only model from {macro_only_model_path}")
        else:
            print(f"WARNING: {macro_only_model_path} not found or incompatible, training anyway")
            args.skip_macro_only = False

    if not args.skip_macro_only:
        macro_only_model, macro_only_history, macro_only_best = macro_train_from_scratch(
            model_template=model,
            train_micro=weighted_train_micro,
            train_macro=train_macro,
            val_micro=weighted_val_micro,
            val_macro=val_macro,
            edge_index=edge_index,
            edge_attr=edge_attr,
            neighbors=neighbors,
            n_epochs=args.macro_epoch,
            lr=args.macro_only_lr,
            rollout_steps=args.eval_rollout_steps,
            deterministic_rollout=args.deterministic_rollout,
        )
        print(f"Best macro-only val loss: {macro_only_best:.6f}")
        torch.save(macro_only_model.state_dict(), macro_only_model_path)

    # ------------------------------------------------------------------
    # 8. Evaluate the three models on the ABM2 test set: pred_move direction
    #    Brier score, hunting KL, prey count MAE and prey eaten MAE
    # ------------------------------------------------------------------
    plot_macro_training(finetune_history, macro_only_history, plots_macro_dir)

    models = {"Micro": model, "Micro+Finetune": finetuned_model, "Macro-only": macro_only_model}
    eval_micro = weighted_eval_micro
    prey_count_idx = feature_names.index("prey_count")
    prey_eaten_idx = EVENT_FEATURE_NAMES.index("prey_eaten")
    true_events = event_counts_from_micro_data(eval_micro)  # (n_eval, T, 4)

    direction_scores, hunting_kl, population_mae, event_mae = {}, {}, {}, {}
    for label, m in models.items():
        direction_scores[label] = {"pred_move": direction_metrics(
            m, eval_micro, weighted_eval_moves, edge_index, edge_attr, neighbors, "pred_move",
        )}
        hunting_kl[label] = {"kl_model_from_abm": hunting_kl_metric(
            m, eval_micro, weighted_eval_moves, edge_index, edge_attr, neighbors,
            n_side=args.griddim, radius=args.radius, alpha=args.alpha,
        )}
        preds = predict_macro_dataset(m, eval_micro, edge_index, edge_attr, neighbors)
        population_mae[label] = {
            "prey_count": (preds[:, :, prey_count_idx] - eval_macro[:, 1:, prey_count_idx]).abs().mean().item()
        }
        event_preds = predict_event_counts_dataset(m, eval_micro, edge_index, edge_attr, neighbors)
        event_mae[label] = {
            "prey_eaten": (event_preds[:, :, prey_eaten_idx] - true_events[:, :, prey_eaten_idx]).abs().mean().item()
        }

    metrics["weighted_direction_metrics"] = direction_scores
    metrics["weighted_hunting_distribution"] = hunting_kl
    metrics["weighted_population_counts_mae"] = population_mae
    metrics["weighted_event_counts_mae"] = event_mae
    _save_metrics(metrics, base)

    print(f"\nDone. All outputs saved under {base}/")


if __name__ == "__main__":
    main()
