from __future__ import annotations

import copy
import math
import random
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ABMs.Chiarella.ChiarellaMarketModel import CLASS_NAMES
from Chiarella.models.diff_sim import (
    DifferentiableChiarellaMarket,
    MACRO_LOSS_COLUMNS,
    SoftMarketState,
    make_initial_state,
    rollout_market_loss,
)
from Chiarella.utilities.data_reader import _time_boundaries


def build_trajectories_from_micro_macro(
    micro_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    device: torch.device,
    drop_initial_steps: int = 5,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> list[dict]:
    """
    Convert ABM CSV output into one trajectory dict per run, spanning the whole
    run; train/val/test are index ranges within it.
    """
    trajectories = []
    macro_indices = macro_df.groupby("run", sort=False).indices
    for run_id, mic in micro_df.groupby("run", sort=True):
        if run_id not in macro_indices:
            continue
        mac = macro_df.iloc[macro_indices[run_id]].sort_values("time").reset_index(drop=True)
        T = len(mac)

        train_end_local, val_end_local = _time_boundaries(max(T - drop_initial_steps, 0), train_frac, val_frac)

        wide = mic.pivot(index="time", columns="trader_id", values=["post_inventory", "post_cash", "action"])
        wide = wide.reindex(mac["time"])

        def per_trader(column: str, dtype) -> torch.Tensor:
            return torch.tensor(wide[column].to_numpy(dtype), device=device)

        def log_of(column: str) -> torch.Tensor:
            return torch.tensor(np.log(mac[column].to_numpy(np.float32).clip(1e-6)), device=device)

        trajectories.append(
            {
                "run": run_id,
                "drop_initial_steps": min(drop_initial_steps, T),
                "train_end": min(drop_initial_steps + train_end_local, T),
                "val_end": min(drop_initial_steps + val_end_local, T),
                "log_price": log_of("price"),
                "log_fundamental": log_of("fundamental"),
                "aggregate_demand": torch.tensor(
                    mac["aggregate_signed_demand"].to_numpy(np.float32), device=device
                ),
                **({"volume": torch.tensor(mac["total_volume"].to_numpy(np.float32), device=device)}
                   if "total_volume" in mac else {}),
                "macro": {
                    col: torch.tensor(mac[col].to_numpy(np.float32), device=device)
                    for col in MACRO_LOSS_COLUMNS if col in mac
                },
                "inventory": per_trader("post_inventory", np.float32),
                "cash": per_trader("post_cash", np.float32),
                "actions": per_trader("action", np.int64),
            }
        )

    return trajectories


_SPLIT_RANGE = {
    "train": lambda traj: (traj["drop_initial_steps"], traj["train_end"]),
    "val": lambda traj: (traj["train_end"], traj["val_end"]),
    "test": lambda traj: (traj["val_end"], traj["log_price"].shape[0]),
}


def _split_bounds(traj: dict, split: str) -> tuple[int, int]:
    if split not in _SPLIT_RANGE:
        raise ValueError(f"Unknown split: {split!r}, expected one of {sorted(_SPLIT_RANGE)}")
    return _SPLIT_RANGE[split](traj)


def _volume_slice(traj: dict, start: int, end: int) -> torch.Tensor | None:
    """True traded volume over [start, end), or None for trajectories without one."""
    volume = traj.get("volume")
    return None if volume is None else volume[start:end]


def _macro_slice(traj: dict, start: int, end: int) -> dict:
    """True macro panel series (MACRO_LOSS_COLUMNS) over [start, end)."""
    return {col: series[start:end] for col, series in traj.get("macro", {}).items()}


def macro_loss_scales(trajectories: list[dict]) -> dict:
    """
    Per-column scale of the macro-series loss: the std of the true series over the
    train ranges of all runs, so every column enters the loss as a z-scored error.
    """
    values: dict = {}
    for traj in trajectories:
        start, end = _split_bounds(traj, "train")
        for col, series in traj.get("macro", {}).items():
            values.setdefault(col, []).append(series[start:end])
    return {col: float(torch.cat(v).std().clamp(min=1e-6)) for col, v in values.items()}


def _all_finite(tensors) -> bool:
    return all(t is None or torch.isfinite(t).all() for t in tensors)


def _accumulate(totals: dict, logs: dict) -> None:
    for k, v in logs.items():
        totals[k] = totals.get(k, 0.0) + v


def _warmup_state(
    traj: dict,
    sim: DifferentiableChiarellaMarket,
    cfg,
    hard: bool = False,
) -> SoftMarketState:
    """No-grad walk from the constant seed through the unsupervised burn-in region."""
    device = traj["log_price"].device
    state = make_initial_state(cfg, device)
    warmup_end = traj["drop_initial_steps"]
    if warmup_end <= 0:
        return state
    lf_seq = traj["log_fundamental"][0:warmup_end]
    with torch.no_grad():
        states, _ = sim.simulate(state, warmup_end, log_fundamentals=lf_seq, hard=hard)
    return states[-1].detach()


def _true_state_at(traj: dict, t0: int, sim: DifferentiableChiarellaMarket, cfg) -> SoftMarketState:
    """True ABM state entering local step `t0` (i.e. at the end of step
    t0 - 1), read from the data rather than from the model's own rollout."""
    device = traj["log_price"].device
    dtype = traj["log_price"].dtype
    if t0 == 0:
        return make_initial_state(cfg, device)
    s = t0 - 1
    rw_len = max(sim.trend_window, sim.vol_window)
    log_p0 = torch.full((1,), math.log(max(cfg.initial_price, 1e-6)), device=device, dtype=dtype)
    log_prices = torch.cat([log_p0, traj["log_price"][:t0]])
    returns = log_prices[1:] - log_prices[:-1]
    return SoftMarketState(
        log_price=log_prices[-1],
        log_fundamental=traj["log_fundamental"][s],
        inventory=traj["inventory"][s],
        cash=traj["cash"][s],
        prev_log_price=log_prices[-2],
        return_window=returns[-rw_len:],
        prev_agg_demand=traj["aggregate_demand"][s],
        prev_action=traj["actions"][s].to(dtype=dtype),
    )


def simulate_full_run(
    traj: dict,
    sim: DifferentiableChiarellaMarket,
    cfg,
    up_to_idx: Optional[int] = None,
    hard: bool = True,
) -> tuple[list[SoftMarketState], list[dict]]:
    """
    Autonomous rollout from the initial state up to local step `up_to_idx`
    (default: the whole trajectory). Used for evaluation/prediction only.

    Returns (states, auxs) where auxs[i] is the transition into local index i,
    i.e. states[i+1] is the predicted state at local index i.
    """
    sim.eval()
    T = up_to_idx if up_to_idx is not None else int(traj["log_price"].shape[0])
    device = traj["log_price"].device
    state = make_initial_state(cfg, device)
    with torch.no_grad():
        lf_seq = traj["log_fundamental"][0:T]
        states, auxs = sim.simulate(state, T, log_fundamentals=lf_seq, hard=hard)
    return states, auxs


def _rollout_windows(
    traj: dict,
    sim: DifferentiableChiarellaMarket,
    cfg,
    rollout_steps: int,
    reseed_from_truth: bool,
):
    """
    Yield (is_train, auxs, target_log_prices, target_volumes, target_macro) for consecutive windows over the
    train range (grad enabled, sim.train()) and then the val range (no grad,
    sim.eval()). The state is detached and carried across windows, or reset to
    the true ABM state at each window start when reseed_from_truth is set.
    """
    sim.train()
    state = None if reseed_from_truth else _warmup_state(traj, sim, cfg, hard=False)
    t0 = traj["drop_initial_steps"]
    for end, is_train in ((traj["train_end"], True), (traj["val_end"], False)):
        sim.train(is_train)
        with torch.set_grad_enabled(is_train):
            while t0 < end:
                steps = min(rollout_steps, end - t0)
                if reseed_from_truth:
                    state = _true_state_at(traj, t0, sim, cfg)
                lf_seq = traj["log_fundamental"][t0:t0 + steps]
                if traj.get("freeze_fundamental_in_window", False):
                    # real data: the fundamental proxy is built from observed closes, so inside a
                    # rollout only its value at the window start is known (no future prices)
                    lf_seq = lf_seq[:1].expand(steps)
                states, auxs = sim.simulate(state, steps, log_fundamentals=lf_seq, hard=False)
                yield (is_train, auxs, traj["log_price"][t0:t0 + steps], _volume_slice(traj, t0, t0 + steps),
                       _macro_slice(traj, t0, t0 + steps))
                state = states[-1].detach()
                t0 += steps


def train_epoch_chained_macro_only(
    trajectories: list[dict],
    sim: DifferentiableChiarellaMarket,
    cfg,
    optimizer: torch.optim.Optimizer,
    rollout_steps: int = 5,
    lambda_price: float = 1.0,
    lambda_activity: float = 0.05,
    reseed_from_truth: bool = False,
    lambda_volume: float = 0.0,
    lambda_macro: float = 0.0,
    macro_scales: dict | None = None,
) -> tuple[dict, dict]:
    """
    One epoch over all trajectories, one optimizer step per train window.

    Default: no-grad warm-up through the burn-in steps, then a chained rollout
    over the train range in `rollout_steps` windows, then a no-grad
    continuation of the same chain over the val range. With
    `reseed_from_truth=True` every window instead starts from the true ABM
    state (`_true_state_at`) and the warm-up is skipped.

    Returns (train_logs, val_logs), each a dict of window-averaged losses.
    """
    order = list(range(len(trajectories)))
    random.shuffle(order)

    train_logs: dict = {}
    val_logs: dict = {}
    n_train_windows = 0
    n_val_windows = 0

    for idx in order:
        windows = _rollout_windows(trajectories[idx], sim, cfg, rollout_steps, reseed_from_truth)
        for is_train, auxs, target_prices, target_volumes, target_macro in windows:
            loss, logs = rollout_market_loss(
                auxs,
                target_log_prices=target_prices,
                lambda_price=lambda_price,
                lambda_activity=lambda_activity,
                target_volumes=target_volumes,
                lambda_volume=lambda_volume,
                target_macro=target_macro,
                macro_scales=macro_scales,
                lambda_macro=lambda_macro,
            )
            if not is_train:
                _accumulate(val_logs, logs)
                n_val_windows += 1
                continue

            optimizer.zero_grad()
            if not torch.isfinite(loss):
                continue
            loss.backward()
            if _all_finite(p.grad for p in sim.parameters()):
                nn.utils.clip_grad_norm_(sim.parameters(), 1.0)
                optimizer.step()
                _accumulate(train_logs, logs)
                n_train_windows += 1
            else:
                optimizer.zero_grad(set_to_none=True)
                optimizer.state.clear()

    train_logs = {k: v / max(n_train_windows, 1) for k, v in train_logs.items()}
    val_logs = {k: v / max(n_val_windows, 1) for k, v in val_logs.items()}
    return train_logs, val_logs


@torch.no_grad()
def evaluate_diff_sim(
    trajectories: list[dict],
    sim: DifferentiableChiarellaMarket,
    cfg,
    split: str,
    lambda_price: float = 1.0,
    lambda_activity: float = 0.05,
    lambda_volume: float = 0.0,
    lambda_macro: float = 0.0,
) -> dict:
    """
    Price-path (plus volume / macro-series terms, if their lambdas are > 0) loss over `split`,
    from a fresh full-run autonomous rollout.
    """
    macro_scales = macro_loss_scales(trajectories) if lambda_macro > 0 else None
    agg_logs: dict = {}
    n = 0
    for traj in trajectories:
        start, end = _split_bounds(traj, split)
        if end <= start:
            continue
        _, auxs = simulate_full_run(traj, sim, cfg, up_to_idx=end, hard=False)
        _, logs = rollout_market_loss(
            auxs[start:end],
            target_log_prices=traj["log_price"][start:end],
            lambda_price=lambda_price,
            lambda_activity=lambda_activity,
            target_volumes=_volume_slice(traj, start, end),
            lambda_volume=lambda_volume,
            target_macro=_macro_slice(traj, start, end),
            macro_scales=macro_scales,
            lambda_macro=lambda_macro,
        )
        _accumulate(agg_logs, logs)
        n += 1
    return {k: v / max(n, 1) for k, v in agg_logs.items()}


def _diff_sim_predictions_from_trajectories(
    trajectories: list[dict],
    sim: DifferentiableChiarellaMarket,
    cfg,
    split: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    class_id = sim.class_id
    for traj in trajectories:
        start, end = _split_bounds(traj, split)
        if end <= start:
            continue
        run_id = int(traj["run"])
        states, auxs = simulate_full_run(traj, sim, cfg, up_to_idx=end, hard=True)

        for i in range(start, end):
            state_next = states[i + 1]
            aux = auxs[i]
            rows.append(
                {
                    "run": run_id,
                    "time": i,
                    "price": float(state_next.log_price.exp().cpu().item()),
                    "prev_price": float(states[i].log_price.exp().cpu().item()),
                    "return": float(aux["ret"].cpu().item()),
                    "trend": float(aux["x"][0, 3].cpu().item()),
                    "volatility": float(aux["x"][0, 4].cpu().item()),
                    "fundamental": float(state_next.log_fundamental.exp().cpu().item()),
                    "mispricing": float((state_next.log_fundamental.exp() - state_next.log_price.exp()).cpu().item()),
                    "aggregate_signed_demand": float(aux["agg_demand"].cpu().item()),
                    "demand_fundamentalist": float(aux["class_demand"][0].cpu().item()),
                    "demand_chartist": float(aux["class_demand"][1].cpu().item()),
                    "demand_noise": float(aux["class_demand"][2].cpu().item()),
                    "avg_inventory_fundamentalist": float(state_next.inventory[class_id == 0].mean().cpu().item()) if (class_id == 0).any() else 0.0,
                    "avg_inventory_chartist": float(state_next.inventory[class_id == 1].mean().cpu().item()) if (class_id == 1).any() else 0.0,
                    "avg_inventory_noise": float(state_next.inventory[class_id == 2].mean().cpu().item()) if (class_id == 2).any() else 0.0,
                    "avg_wealth_fundamentalist": float(aux["wealth_next"][class_id == 0].mean().cpu().item()) if (class_id == 0).any() else 0.0,
                    "avg_wealth_chartist": float(aux["wealth_next"][class_id == 1].mean().cpu().item()) if (class_id == 1).any() else 0.0,
                    "avg_wealth_noise": float(aux["wealth_next"][class_id == 2].mean().cpu().item()) if (class_id == 2).any() else 0.0,
                    "total_volume": float(aux["total_volume"].cpu().item()),
                }
            )
    return pd.DataFrame(rows)


MACRO_COMPARISON_COLUMNS = [
    "price",
    "return",
    "volatility",
    "mispricing",
    "aggregate_signed_demand",
    "total_volume",
    "demand_fundamentalist",
    "demand_chartist",
    "demand_noise",
    "avg_inventory_fundamentalist",
    "avg_inventory_chartist",
    "avg_inventory_noise",
    "avg_wealth_fundamentalist",
    "avg_wealth_chartist",
    "avg_wealth_noise",
]


def macro_comparison_metrics(abm_macro: pd.DataFrame, pred_macro: pd.DataFrame) -> dict:
    """
    Step-aligned (same run, same time) numeric comparison between a ground-truth
    macro trajectory and a diff-sim closed-loop rollout prediction: MAE plus
    both means, for every macro panel column. Used to build one comparable
    row per model variant / split in the results summary table.
    """
    if len(abm_macro) == 0 or len(pred_macro) == 0:
        return {}
    merged = abm_macro.merge(pred_macro, on=["run", "time"], suffixes=("_abm", "_pred"))
    if len(merged) == 0:
        return {}
    metrics: dict = {}
    for col in MACRO_COMPARISON_COLUMNS:
        a = merged[f"{col}_abm"].to_numpy(dtype=float)
        p = merged[f"{col}_pred"].to_numpy(dtype=float)
        metrics[f"{col}_mae"] = float(np.abs(a - p).mean())
        metrics[f"{col}_mean_abm"] = float(a.mean())
        metrics[f"{col}_mean_model"] = float(p.mean())
    return metrics


def _micro_comparison_from_diff_sim(
    trajectories: list[dict],
    sim: DifferentiableChiarellaMarket,
    cfg,
    split: str,
) -> pd.DataFrame:
    """
    Run the diff sim in hard-action mode and collect per-agent action records
    for micro comparison against the ABM.
    """
    trader_class = np.asarray(CLASS_NAMES)[sim.class_id.cpu().numpy()]
    n_traders = len(trader_class)
    frames: list[pd.DataFrame] = []
    for traj in trajectories:
        start, end = _split_bounds(traj, split)
        if end <= start:
            continue
        run_id = int(traj["run"])
        _, auxs = simulate_full_run(traj, sim, cfg, up_to_idx=end, hard=True)

        for i in range(start, end):
            aux = auxs[i]
            if "probs" not in aux:
                continue
            probs_t = aux["probs"].clamp(min=1e-8)
            actions = torch.multinomial(probs_t, num_samples=1).squeeze(-1).cpu().numpy()
            probs = probs_t.cpu().numpy().astype(np.float64)
            frames.append(
                pd.DataFrame(
                    {
                        "run": run_id,
                        "time": i,
                        "trader_id": np.arange(n_traders),
                        "trader_class": trader_class,
                        "action": actions.astype(np.int64),
                        "p_sell": probs[:, 0],
                        "p_hold": probs[:, 1],
                        "p_buy": probs[:, 2],
                    }
                )
            )
    if not frames:
        return pd.DataFrame(
            columns=["run", "time", "trader_id", "trader_class", "action", "p_sell", "p_hold", "p_buy"]
        )
    return pd.concat(frames, ignore_index=True)


# Final lr of the macro cosine schedule, as a fraction of the initial lr.
MACRO_LR_MIN_FACTOR = 0.01


def train_diff_sim(
    trajectories: list[dict],
    sim: DifferentiableChiarellaMarket,
    cfg,
    n_epochs: int = 50,
    lr: float = 3e-4,
    rollout_steps: int = 5,
    lambda_price: float = 1.0,
    lambda_activity: float = 0.05,
    reseed_from_truth: bool = False,
    lambda_volume: float = 0.0,
    rollout_curriculum: list[int] | None = None,
    lambda_macro: float = 0.0,
) -> tuple[DifferentiableChiarellaMarket, dict, float]:
    """
    Macro-only differentiable-simulator training on the price path (see
    `train_epoch_chained_macro_only` for the two rollout regimes).

    The lr follows a cosine decay from lr to lr * MACRO_LR_MIN_FACTOR over n_epochs.

    rollout_curriculum (e.g. [1, 5]) splits the epochs into equal stages with
    these window lengths, overriding rollout_steps; validation losses of
    different window lengths are not comparable, so the best checkpoint is
    tracked within the last stage only.

    lambda_macro > 0 adds the macro panel series (MACRO_LOSS_COLUMNS), each scaled
    by `macro_loss_scales`, to the loss.

    Returns the model restored to its best checkpoint by validation loss_total.
    """
    macro_scales = macro_loss_scales(trajectories) if lambda_macro > 0 else None
    if macro_scales:
        print("Macro-series loss scales (std over train): "
              + ", ".join(f"{c}={v:.4g}" for c, v in macro_scales.items()))
    stages = list(rollout_curriculum) if rollout_curriculum else [rollout_steps]
    optimizer = torch.optim.Adam(sim.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * MACRO_LR_MIN_FACTOR
    )

    best_val_loss = float("inf")
    best_state = None
    history: dict = {"train_loss": [], "val_loss": []}

    mode_label = "reseed-from-truth per window" if reseed_from_truth else "chained autonomous rollout"
    print(f"\n===== START DIFFERENTIABLE MARKET ROLLOUT TRAINING (macro-only, price-path loss, {mode_label}) =====")
    print(f"LR schedule: cosine {lr:g} -> {lr * MACRO_LR_MIN_FACTOR:g}\n")

    try:
        for epoch in range(n_epochs):
            stage = min(epoch * len(stages) // max(n_epochs, 1), len(stages) - 1)
            if stage > 0 and epoch == -(-stage * n_epochs // len(stages)):
                best_val_loss, best_state = float("inf"), None
                print(f"Curriculum: window length {stages[stage]} from epoch {epoch}")
            current_lr = optimizer.param_groups[0]["lr"]
            train_logs, val_logs = train_epoch_chained_macro_only(
                trajectories, sim, cfg, optimizer,
                rollout_steps=stages[stage],
                lambda_price=lambda_price,
                lambda_activity=lambda_activity,
                reseed_from_truth=reseed_from_truth,
                lambda_volume=lambda_volume,
                lambda_macro=lambda_macro,
                macro_scales=macro_scales,
            )
            scheduler.step()

            t_loss = train_logs.get("loss_total", float("nan"))
            e_loss = val_logs.get("loss_total", float("nan"))
            history["train_loss"].append(t_loss)
            history["val_loss"].append(e_loss)

            print(
                f"Epoch {epoch:03d} | lr={current_lr:.2e} | "
                f"train={t_loss:.6f}  price={train_logs.get('loss_price', float('nan')):.5f} | "
                f"val={e_loss:.6f}  val_price={val_logs.get('loss_price', float('nan')):.5f}"
                + (f"  val_volume={val_logs.get('loss_volume', float('nan')):.4f}" if lambda_volume > 0 else "")
                + (f"  val_macro={val_logs.get('loss_macro', float('nan')):.4f}" if lambda_macro > 0 else "")
            )

            if math.isfinite(e_loss) and e_loss < best_val_loss:
                best_val_loss = e_loss
                best_state = copy.deepcopy(sim.state_dict())

    except KeyboardInterrupt:
        print(f"\nInterrupted. Best validation loss = {best_val_loss:.6f}")

    print("\n===== TRAINING FINISHED =====")
    if best_state is not None:
        sim.load_state_dict(best_state)

    return sim, history, best_val_loss
