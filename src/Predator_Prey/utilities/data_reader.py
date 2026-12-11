import os

import torch

from ABMs.Predator_prey.PredatorPreyModel import csv_reader
from Predator_Prey.utilities.utilities import error

# Same order as the substep snapshots written by the Julia ABMs. Each
# consecutive pair is the before/after of one event type.
SUBSTEP_NAMES = (
    "x_t",
    "x_t_prey_move",
    "x_t_prey_birth",
    "x_t_pred_move",
    "x_t_pred_death",
    "x_t1",
)
N_SUBSTEPS = len(SUBSTEP_NAMES)

STAGE_NAMES = ("prey_move", "prey_birth", "pred_move", "pred_death", "pred_birth")
N_STAGES = len(STAGE_NAMES)


def micro_data_path(data_dir, run):
    return os.path.join(data_dir, f"train_micro_states_{run}.csv")


def moves_data_path(data_dir, run):
    return os.path.join(data_dir, f"train_micro_moves_{run}.csv")


def load_move_events(args, run, data_dir=None):
    """Read the (step, stage, src, dst) move log written by the Julia ABM (log_move!
    in PredatorPreyModel.jl / _weighted.jl), i.e. the actual destination of every
    prey_move/pred_move.
    """
    if data_dir is None:
        data_dir = getattr(args, "standard_micro_dir", "output/data")

    path = moves_data_path(data_dir, run)
    if not os.path.exists(path):
        error(f"Predator-prey move-event data file not found: {path}")

    return csv_reader(path)


def micro_dataframe_to_tensor(df, device, hunger_norm=6.0):
    """Convert one run's substep-resolved micro CSV into a tensor of shape
    (T, N_SUBSTEPS, N, 3), channels = [prey_occ, predator_occ,
    predator_hunger / hunger_norm]."""
    T = int(df["step"].max()) + 1
    N = int(df["node"].max()) + 1

    expected_rows = T * N_SUBSTEPS * N
    if len(df) != expected_rows:
        error(
            "Unexpected row count in predator-prey micro CSV: "
            f"got {len(df)}, expected {expected_rows} (T={T}, substeps={N_SUBSTEPS}, N={N})"
        )

    df = df.sort_values(["step", "substep", "node"]).reset_index(drop=True)

    prey = torch.tensor(df["prey_occ"].to_numpy(), dtype=torch.float32, device=device)
    pred = torch.tensor(df["predator_occ"].to_numpy(), dtype=torch.float32, device=device)
    hunger = torch.tensor(
        df["predator_hunger"].to_numpy(), dtype=torch.float32, device=device
    ) / hunger_norm

    features = torch.stack([prey, pred, hunger], dim=-1)
    return features.view(T, N_SUBSTEPS, N, 3)


def data_reader(args, device, run, data_dir=None):
    if data_dir is None:
        data_dir = getattr(args, "standard_micro_dir", "output/data")

    path = micro_data_path(data_dir, run)
    if not os.path.exists(path):
        error(f"Predator-prey micro data file not found: {path}")

    df = csv_reader(path)
    hunger_norm = float(getattr(args, "hunger_death_threshold", 6))
    return micro_dataframe_to_tensor(df, device, hunger_norm=hunger_norm)


def prey_occ(x):
    return x[..., 0]


def predator_occ(x):
    return x[..., 1]


def predator_hunger(x):
    return x[..., 2]


def population_counts(x):
    """x: (..., N, 3) -> (prey_count, predator_count), summed over the node dim."""
    return x[..., 0].sum(dim=-1), x[..., 1].sum(dim=-1)


def stage_transition(data, stage_idx):
    """data: (n_runs, T, N_SUBSTEPS, N, 3) -> (x_before, x_after), each
    (n_runs, T, N, 3), for the substep at STAGE_NAMES[stage_idx]."""
    return data[:, :, stage_idx], data[:, :, stage_idx + 1]
