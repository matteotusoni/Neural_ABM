import argparse
import inspect

import torch


def get_device():
    if torch.cuda.is_available():
        # benchmark=True lets cuDNN pick algorithms via runtime timing, which
        # varies run-to-run independently of --seed; keep it off so a given
        # seed reproduces bit-for-bit.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def positive_int(value):
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f"value must be > 0 (got {ivalue})")
    return ivalue


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base_dir",
        default="results/predator_prey",
        help="Root directory for all outputs (models, plots, data). "
             "Each experiment (e.g. seed) should use its own base_dir.",
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--hidden_dim", default=32, type=positive_int)
    parser.add_argument("--Time", default=15, type=positive_int, help="ABM time simulation")
    parser.add_argument("--lr", default=1e-4, type=float, help="Learning rate")
    parser.add_argument(
        "--lr_schedule", default="none", choices=["none", "cosine"],
        help="Micro training LR schedule: cosine decays --lr to --lr * --lr_min_factor over --N_epoch",
    )
    parser.add_argument("--lr_min_factor", default=0.01, type=float)
    parser.add_argument("--N_epoch", default=40, type=positive_int)
    parser.add_argument("--n_run", default=50, type=positive_int, help="Number of simulations")
    parser.add_argument("--griddim", default=8, type=positive_int)
    parser.add_argument("--ABM_sim", action="store_true", help="Run the predator-prey ABMs (ABM1 + ABM2) first")
    parser.add_argument(
        "--device", choices=("cpu", "auto"), default="cpu",
        help="Training device (auto selects an accelerator when available)",
    )
    parser.add_argument("--macro_epoch", default=20, type=positive_int)
    parser.add_argument(
        "--macro_only_lr", default=1e-4, type=float,
        help="Learning rate for the macro-only model trained from scratch",
    )
    parser.add_argument(
        "--macro_finetune_lr", default=1e-4, type=float,
        help="Learning rate for macro fine-tuning of the micro-pretrained model",
    )
    parser.add_argument(
        "--deterministic_rollout", action="store_true",
        help="Use softmax instead of Gumbel-softmax for destination sampling during macro training rollouts",
    )
    parser.add_argument("--skip_micro", action="store_true",
                        help="Skip micro training; load from models/rollout_model.pt")
    parser.add_argument("--skip_finetune", action="store_true",
                        help="Skip macro finetuning; load from models/finetuned_model.pt")
    parser.add_argument("--skip_macro_only", action="store_true",
                        help="Skip macro-only training; load from models/macro_only_model.pt")
    parser.add_argument("--micro_only", action="store_true",
                        help="Run only the standard micro pipeline (train + micro plots); "
                             "skip weighted data generation and macro finetuning/training entirely")
    parser.add_argument("--rollout_tau", default=1.0, type=float)
    parser.add_argument("--lambda_state", default=1.0, type=float)
    parser.add_argument("--lambda_move", default=1.0, type=float)
    parser.add_argument("--lambda_capacity", default=5.0, type=float)
    parser.add_argument("--eval_rollout_steps", default=5, type=positive_int)
    parser.add_argument(
        "--n_workers", default=1, type=int,
        help="Parallel workers for ABM simulation (0 or 1 = one worker)",
    )
    parser.add_argument("--n_prey",       default=15, type=positive_int,
                        help="Initial prey cells (must be <= griddim^2)")
    parser.add_argument("--n_predators",  default=5, type=positive_int,
                        help="Initial predator cells (must be <= griddim^2)")
    parser.add_argument("--prey_reproduce", default=0.2, type=float,
                        help="Prey reproduction probability per step")
    parser.add_argument("--pred_reproduce", default=0.0, type=float,
                        help="Predator reproduction probability (only if just fed). Must be 0: the GNN "
                             "has no predator-birth stage")
    parser.add_argument("--hunger_death_threshold", default=16, type=positive_int,
                        help="Predator dies of starvation once steps-since-last-meal exceeds this. Must be "
                             ">= --Time so starvation never fires (the GNN has no death stage); also the "
                             "hunger normalization constant")
    parser.add_argument("--hunting_radius", default=1.0, type=float,
                        help="ABM1: predator hunts prey within this radius, otherwise random walk")
    parser.add_argument("--sensing_radius", default=2, type=positive_int,
                        help="Graph radius for the GNN message passing (moves are always 1 cell)")

    parser.add_argument(
        "--standard_micro_dir",
        default=None,
        help="Directory containing standard micro CSVs (default: <base_dir>/output/data_standard)",
    )
    parser.add_argument(
        "--weighted_micro_dir",
        default=None,
        help="Directory containing weighted micro CSVs (default: <base_dir>/output/data_weighted)",
    )

    # ABM2 (weighted) predator hunting
    parser.add_argument("--alpha", default=3.0, type=float,
                        help="ABM2: distance kernel exponent (w = 1/d^alpha)")
    parser.add_argument("--radius", default=2, type=int,
                        help="ABM2: predator sensing radius for the weighted prey-density score")

    args = parser.parse_args()

    # Resolve data directory defaults relative to base_dir
    import os
    if args.standard_micro_dir is None:
        args.standard_micro_dir = os.path.join(args.base_dir, "output", "data_standard")
    if args.weighted_micro_dir is None:
        args.weighted_micro_dir = os.path.join(args.base_dir, "output", "data_weighted")

    return args


def error(msg, file=None, line=None):
    if file is None or line is None:
        frame = inspect.stack()[1]
        file = frame.filename
        line = frame.lineno

    print(f'\033[91mError in file "{file}", line {line}:\n   {msg}\033[0m')
    raise SystemExit(1)


def warn(msg):
    print(f"\033[93mWarning: {msg}\033[0m")


def ok(msg):
    print(f"\033[92m{msg}\033[0m")
