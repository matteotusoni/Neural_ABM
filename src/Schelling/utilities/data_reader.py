import os

import pandas as pd
import torch

from Schelling.utilities.utilities import error


def micro_dataframe_to_tensor(df, device, n_groups):
    """Raw micro CSV rows -> [occupancy, one-hot group channels] per row."""
    node_class = torch.tensor(df["node_class"].to_numpy(), dtype=torch.float32, device=device)
    occupancy = torch.tensor(df["x_state"].to_numpy(), dtype=torch.float32, device=device)

    if int(node_class.max().item()) > n_groups:
        error(f"Found group id {int(node_class.max().item())} in CSV but n_groups={n_groups}.")

    group_channels = torch.zeros(node_class.numel(), n_groups, device=device)
    occupied_mask = occupancy > 0.5
    if occupied_mask.any():
        indices = torch.arange(node_class.numel(), device=device)[occupied_mask]
        group_channels[indices, node_class[occupied_mask].long() - 1] = occupancy[occupied_mask]

    return torch.cat([occupancy.unsqueeze(-1), group_channels], dim=-1)


def micro_data_path(data_dir, run):
    return os.path.join(data_dir, f"train_micro_states_{run}.csv")


def read_micro_run(path, n_groups, device):
    """One micro CSV -> (T, N, 1 + n_groups) tensor."""
    if not os.path.exists(path):
        error(f"Missing {path}. Did you run the Schelling simulator?")
    df = pd.read_csv(path)
    T = int(df.step.iloc[-1]) + 1
    N = int(df.node.iloc[-1]) + 1
    return micro_dataframe_to_tensor(df, device=device, n_groups=n_groups).reshape(T, N, 1 + n_groups)


def load_micro_runs(data_dir, n_run, n_groups, device):
    """Runs 0..n_run-1 -> (n_run, T, N, 1 + n_groups) tensor."""
    return torch.stack(
        [read_micro_run(micro_data_path(data_dir, run), n_groups, device) for run in range(n_run)],
        dim=0,
    )
