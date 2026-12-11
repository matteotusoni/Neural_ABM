import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ABMs.Chiarella.ChiarellaMarketModel import CHARTIST_HISTORY_LAGS

CHARTIST_PRICE_LAG_COLUMNS = [f"price_lag_{lag}" for lag in CHARTIST_HISTORY_LAGS]
CHARTIST_RETURN_LAG_COLUMNS = [f"return_lag_{lag}" for lag in CHARTIST_HISTORY_LAGS]


FEATURE_COLUMNS = [
    "price",
    "prev_price",
    "return",
    "trend",
    "volatility",
    "fundamental",
    "mispricing",
    "log_mispricing",
    "prev_agg_demand",
    "inventory",
    "cash",
    "wealth",
    "inventory_norm",
    "cash_norm",
    "wealth_norm",
    "prev_action",
    *CHARTIST_PRICE_LAG_COLUMNS,
    *CHARTIST_RETURN_LAG_COLUMNS,
]


@dataclass
class MarketDataBundle:
    train_micro: pd.DataFrame
    test_micro: pd.DataFrame
    val_micro: pd.DataFrame
    train_macro: pd.DataFrame
    test_macro: pd.DataFrame
    val_macro: pd.DataFrame
    feature_columns: list[str]


class MarketMicroDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, feature_columns: list[str]):
        self.frame = frame.reset_index(drop=True)
        self.feature_columns = feature_columns
        self.x = torch.tensor(self.frame[feature_columns].to_numpy(dtype=np.float32))
        self.y = torch.tensor(self.frame["action"].to_numpy(dtype=np.int64))
        self.class_id = torch.tensor(self.frame["class_id"].to_numpy(dtype=np.int64))
        self.score = torch.tensor(self.frame["score"].to_numpy(dtype=np.float32))
        self.signed_order = torch.tensor(
            self.frame["executed_size"].to_numpy(dtype=np.float32)
        )
        self.run = torch.tensor(self.frame["run"].to_numpy(dtype=np.int64))
        self.time = torch.tensor(self.frame["time"].to_numpy(dtype=np.int64))

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        return {
            "features": self.x[idx],
            "action": self.y[idx],
            "class_id": self.class_id[idx],
            "score": self.score[idx],
            "signed_order": self.signed_order[idx],
            "run": self.run[idx],
            "time": self.time[idx],
        }


def read_market_panel(paths, usecols=None) -> pd.DataFrame:
    return pd.concat([pd.read_csv(path, usecols=usecols) for path in paths], ignore_index=True)


def load_market_runs(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    micro_files = sorted(
        os.path.join(data_dir, name) for name in os.listdir(data_dir) if name.startswith("market_micro_run_")
    )
    macro_files = sorted(
        os.path.join(data_dir, name) for name in os.listdir(data_dir) if name.startswith("market_macro_run_")
    )
    return read_market_panel(micro_files), read_market_panel(macro_files)


def _time_boundaries(n_steps: int, train_frac: float, val_frac: float) -> tuple[int, int]:
    if n_steps <= 1:
        return n_steps, n_steps

    train_end = int(np.floor(train_frac * n_steps))
    val_end = int(np.floor((train_frac + val_frac) * n_steps))

    if n_steps >= 3:
        train_end = min(max(train_end, 1), n_steps - 2)
        val_end = min(max(val_end, train_end + 1), n_steps - 1)
    else:
        train_end = min(max(train_end, 1), n_steps)
        val_end = min(max(val_end, train_end), n_steps)

    return train_end, val_end


def split_by_time(
    micro_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    drop_initial_steps: int = 5,
) -> MarketDataBundle:
    if train_frac <= 0 or val_frac < 0 or test_frac < 0:
        raise ValueError("split fractions must be non-negative and train_frac must be positive")
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("train/val/test fractions must sum to 1.0")

    splits = ("train", "val", "test")
    parts: dict[tuple[str, str], list[pd.DataFrame]] = {
        (kind, split): [] for kind in ("micro", "macro") for split in splits
    }

    micro_indices = micro_df.groupby("run", sort=False).indices
    for run_id, run_macro in macro_df.groupby("run", sort=True):
        run_macro = run_macro.sort_values("time").iloc[max(drop_initial_steps, 0):]
        if len(run_macro) == 0:
            continue

        times = run_macro["time"].to_numpy()
        train_end, val_end = _time_boundaries(len(times), train_frac, val_frac)
        run_micro = micro_df.iloc[micro_indices.get(run_id, [])]
        for split, split_times in zip(splits, (times[:train_end], times[train_end:val_end], times[val_end:])):
            parts["macro", split].append(run_macro[run_macro["time"].isin(split_times)])
            parts["micro", split].append(run_micro[run_micro["time"].isin(split_times)])

    def _combine(kind: str, split: str, template: pd.DataFrame) -> pd.DataFrame:
        non_empty = [part for part in parts[kind, split] if len(part)]
        if not non_empty:
            return template.iloc[0:0].copy()
        return pd.concat(non_empty, ignore_index=True)

    return MarketDataBundle(
        train_micro=_combine("micro", "train", micro_df),
        test_micro=_combine("micro", "test", micro_df),
        val_micro=_combine("micro", "val", micro_df),
        train_macro=_combine("macro", "train", macro_df),
        test_macro=_combine("macro", "test", macro_df),
        val_macro=_combine("macro", "val", macro_df),
        feature_columns=FEATURE_COLUMNS,
    )
