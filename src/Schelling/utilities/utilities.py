import argparse
import inspect
import json
import os
import random

import torch
import torch.nn.functional as F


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
        default=None,
        help="Root directory for all outputs (models, plots, data). "
             "Each ABM experiment should use its own base_dir.",
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--hidden_dim", default=64, type=positive_int)
    parser.add_argument("--Time", default=15, type=positive_int, help="ABM time simulation")
    parser.add_argument("--lr", default=0.005, type=float, help="Learning rate")
    parser.add_argument(
        "--lr_schedule", default="cosine", choices=["none", "cosine"],
        help="Micro training LR schedule: cosine decays --lr to --lr * --lr_min_factor over --N_epoch",
    )
    parser.add_argument("--lr_min_factor", default=0.01, type=float)
    parser.add_argument("--N_epoch", default=30, type=positive_int)
    parser.add_argument("--n_run", default=50, type=positive_int, help="Number of simulations")
    parser.add_argument("--N_agents", default=None, type=positive_int, help="Number of agents")
    parser.add_argument("--griddim", default=16, type=positive_int)
    parser.add_argument("--ablation", action="store_true",
                        help="Sample agent count, weighted threshold and distance exponent from the seed.")
    parser.add_argument("--ngroups", default=3, type=positive_int)
    parser.add_argument("--ABM_sim", action=argparse.BooleanOptionalAction, default=True,
                        help="Run the Schelling ABM first (--no-ABM_sim to reuse existing CSVs)")
    parser.add_argument("--macro_epoch", default=20, type=positive_int)
    parser.add_argument(
        "--macro_only_lr", default=0.001, type=float,
        help="Learning rate for the macro-only model trained from scratch",
    )
    parser.add_argument(
        "--macro_finetune_lr", default=0.001, type=float,
        help="Learning rate for macro fine-tuning of the micro-pretrained model",
    )
    parser.add_argument(
        "--macro_supervision_mode", default="trajectory", choices=["trajectory", "final"],
        help="Compare every rolled-out macro timestep ('trajectory') or only the final one ('final')",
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
    parser.add_argument("--lambda_state", default=1.0, type=float)
    parser.add_argument("--lambda_move", default=1.0, type=float)
    parser.add_argument("--lambda_capacity", default=10.0, type=float)
    parser.add_argument("--lambda_mass", default=5.0, type=float)
    parser.add_argument("--lambda_group_mass", default=5.0, type=float)
    parser.add_argument("--lambda_consistency", default=1.0, type=float)
    parser.add_argument("--eval_rollout_steps", default=15, type=positive_int)
    parser.add_argument(
        "--n_workers", default=4, type=int,
        help="Parallel threads launching ABM simulations (0 = one per CPU core)",
    )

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
    parser.add_argument(
        "--weighted_macro_dir",
        default=None,
        help="Directory where weighted macro-supervision CSVs are generated (default: <base_dir>/output/macro_weighted)",
    )

    # weighted Schelling variant
    parser.add_argument("--threshold_weighted", default=None, type=float,
                        help="Weighted happiness threshold")
    parser.add_argument("--alpha", default=None, type=float,
                        help="Distance kernel exponent (w = 1/d^alpha)")
    parser.add_argument("--radius", default=2, type=int,
                        help="Neighborhood radius for weighted model")

    args = parser.parse_args()
    if args.ablation:
        rng = random.Random(args.seed)
        n_agents = rng.randint(80, 160)
        threshold_weighted = round(rng.uniform(2, 3), 3)
        alpha = round(rng.uniform(0.2, 1), 3)
    else:
        n_agents = {16: 120, 64: 2000}.get(args.griddim, 30)
        threshold_weighted, alpha = 1.5, 1.0
    if args.N_agents is None:
        args.N_agents = n_agents
    if args.threshold_weighted is None:
        args.threshold_weighted = threshold_weighted
    if args.alpha is None:
        args.alpha = alpha
    if args.base_dir is None:
        if args.ablation:
            args.base_dir = f"ablation/ablation_{args.seed}"
        else:
            args.base_dir = f"results_schelling_{args.griddim}/schelling_{args.seed}"

    if args.standard_micro_dir is None:
        args.standard_micro_dir = os.path.join(args.base_dir, "output", "data_standard")
    if args.weighted_micro_dir is None:
        args.weighted_micro_dir = os.path.join(args.base_dir, "output", "data_weighted")
    if args.weighted_macro_dir is None:
        args.weighted_macro_dir = os.path.join(args.base_dir, "output", "macro_weighted")

    return args


def resolve_worker_count(args):
    cpu_count = os.cpu_count() or 1
    requested = args.n_workers if args.n_workers > 0 else cpu_count
    return max(1, min(requested, args.n_run, cpu_count))


def rollout_error_by_horizon(model, data, edge_index, edge_attr, coords, max_horizon):
    errors = {horizon: [] for horizon in range(1, max_horizon + 1)}
    model.eval()
    if not errors:
        return {}

    with torch.no_grad():
        for run in data:
            for start in range(len(run) - 1):
                x0 = run[start]
                steps = min(max_horizon, len(run) - start - 1)
                target_occupied_count = int(round(float(x0[:, 0].sum().item())))
                states, _ = model.rollout(
                    x0, edge_index, edge_attr, coords, steps=steps, hard=False,
                    project_exact_count=True, target_occupied_count=target_occupied_count,
                )
                for horizon, pred in enumerate(states[1:], start=1):
                    errors[horizon].append(F.mse_loss(pred, run[start + horizon]).item())

    return {horizon: sum(values) / max(len(values), 1) for horizon, values in errors.items()}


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


def ensure_dir(outpath):
    folder = os.path.dirname(outpath)
    if folder:
        os.makedirs(folder, exist_ok=True)


def save_metrics(metrics, base):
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


def error(msg, file=None, line=None):
    if file is None or line is None:
        frame = inspect.stack()[1]
        file = frame.filename
        line = frame.lineno

    print(f'\033[91mError in file "{file}", line {line}:\n   {msg}\033[0m')
    raise SystemExit(1)
