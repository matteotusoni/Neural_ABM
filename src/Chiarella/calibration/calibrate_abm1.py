import argparse
import concurrent.futures
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kurtosis, qmc

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ABMs.Chiarella.ChiarellaMarketModel import (
    CLASS_NAMES,
    ChiarellaMarketABM,
    MarketConfig,
    _safe_masked_mean,
    per_class,
    trader_classes,
)
from Chiarella.utilities.data_reader import _time_boundaries
from Chiarella.utilities.train_diff import MACRO_COMPARISON_COLUMNS, macro_comparison_metrics
from Chiarella.utilities.utilities import (
    args_from_parameters_csv,
    build_standard_market_config,
    build_weighted_true_params,
)


# Default search box of every ABM1 parameter that can be calibrated.
PARAM_BOUNDS = {
    "fund_score_coef": (0.0, 20.0),
    "fund_buy_threshold": (0.0, 0.5),
    "fund_sell_threshold": (-0.5, 0.0),
    "chart_score_coef": (-200.0, 200.0),
    "chart_buy_threshold": (0.0, 0.5),
    "chart_sell_threshold": (-0.5, 0.0),
    "noise_buy_prob": (0.0, 0.5),
    "noise_sell_prob": (0.0, 0.5),
    "impact_strength": (0.001, 0.1),
    "score_noise_std": (0.01, 1.0),
}
DEFAULT_PARAMS = [
    "fund_buy_threshold",
    "fund_sell_threshold",
    "chart_score_coef",
    "chart_buy_threshold",
    "chart_sell_threshold",
]
PATH_TARGETS = [
    "price",
    "return",
    "aggregate_signed_demand",
    "demand_fundamentalist",
    "demand_chartist",
    "demand_noise",
    "total_volume",
]
SPLITS = ("train", "val", "test")


def get_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", default="results/market_0",
                        help="run_chiarella.py output folder (metrics/parameters.csv and the ABM2 data)")
    parser.add_argument("--target_data_dir", default=None,
                        help="ABM2 macro CSVs (default: <base_dir>/output/data_weighted)")
    parser.add_argument("--out_dir", default=None, help="Default: <base_dir>/calibration")
    parser.add_argument("--params", nargs="+", default=DEFAULT_PARAMS, choices=list(PARAM_BOUNDS),
                        help="ABM1 parameters to calibrate; the others keep their ABM1 value")
    parser.add_argument("--bounds", nargs="*", default=[],
                        help="Override search bounds, e.g. chart_score_coef:-100:100")
    parser.add_argument("--loss", default="path", choices=["path", "moments"])
    parser.add_argument("--targets", nargs="+", default=["price"], choices=PATH_TARGETS,
                        help="--loss path: macro series compared step by step (price as log price), "
                             "each MSE normalized by the target variance")
    parser.add_argument("--fit_split", default="train", choices=["train", "val"],
                        help="Time segment of the ABM2 macro the loss is computed on")
    parser.add_argument("--noise_offset", type=int, default=0,
                        help="Trader draws from run seed + offset, fundamental shocks from the run seed: "
                             "true fundamental path, trader noise independent of ABM2's (0 = same noise)")
    parser.add_argument("--eval_noise_offsets", type=int, nargs="*", default=[],
                        help="Also evaluate every candidate with these trader-noise offsets (true "
                             "fundamental) and report the mean, as the neural models are evaluated")
    parser.add_argument("--seed_offset", type=int, default=0,
                        help="Candidate run seeds = ABM2 run seeds + offset (0 = common random numbers)")
    parser.add_argument("--n_global", type=int, default=1024, help="Latin hypercube samples")
    parser.add_argument("--n_local", type=int, default=8, help="Nelder-Mead starts (best global points)")
    parser.add_argument("--local_maxiter", type=int, default=300)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0, help="Seed of the Latin hypercube")
    parser.add_argument("--n_plot_runs", type=int, default=4)
    parser.add_argument("--check_fast_sim", action="store_true",
                        help="Check the vectorized simulator against ChiarellaMarketABM on one run and exit")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# Vectorized ABM1
# --------------------------------------------------------------------------- #

def draw_random_streams(config: MarketConfig) -> tuple[np.ndarray, np.ndarray]:
    """Replay the RNG calls of ChiarellaMarketABM.simulate in their order.

    Returns the standard-normal fundamental shocks (T,) and the per-trader draws
    (T, N): uniform for noise traders, standard normal for the others.
    rng.normal(0, s) is 0 + s * rng.standard_normal(), so the stream is the same.
    """
    config.validate()
    rng = np.random.default_rng(config.seed)
    is_noise = np.array(trader_classes(config)) == "noise"
    shocks = np.empty(config.time_steps)
    draws = np.empty((config.time_steps, config.n_traders))
    for t in range(config.time_steps):
        shocks[t] = rng.standard_normal()
        for i in range(config.n_traders):
            draws[t, i] = rng.random() if is_noise[i] else rng.standard_normal()
    return shocks, draws


def build_streams(base_config: dict, run_seed: int, noise_offset: int = 0) -> tuple:
    """(seed, shocks, draws): fundamental shocks of run_seed, trader draws of run_seed + noise_offset."""
    shocks, draws = draw_random_streams(MarketConfig(**{**base_config, "seed": run_seed}))
    if noise_offset:
        draws = draw_random_streams(MarketConfig(**{**base_config, "seed": run_seed + noise_offset}))[1]
    return run_seed, shocks, draws


def simulate_macro(config: MarketConfig, shocks: np.ndarray, draws: np.ndarray) -> pd.DataFrame:
    """ABM1 with the given random streams; same macro columns as save_simulation."""
    cfg = config
    cfg.validate()
    classes = np.array(trader_classes(cfg))
    masks = {cls: classes == cls for cls in CLASS_NAMES}
    is_fund, is_chart, is_noise = masks["fundamentalist"], masks["chartist"], masks["noise"]
    n = cfg.n_traders
    trade_size = np.array([per_class(cfg, "trade_size")[c] for c in classes], dtype=np.int64)
    initial_cash = per_class(cfg, "initial_cash")
    cash = np.array([initial_cash[c] for c in classes], dtype=np.float64)
    inventory = np.full(n, cfg.initial_inventory, dtype=np.int64)
    buy_thr = np.where(is_fund, cfg.fund_buy_threshold, cfg.chart_buy_threshold)
    sell_thr = np.where(is_fund, cfg.fund_sell_threshold, cfg.chart_sell_threshold)
    noise_z = cfg.score_noise_std * draws
    noise_buy = draws < cfg.noise_buy_prob
    noise_sell = ~noise_buy & (draws < cfg.noise_buy_prob + cfg.noise_sell_prob)
    log_anchor = math.log(max(cfg.fundamental_anchor, 1e-6))

    price = prev_price = cfg.initial_price
    fundamental = cfg.initial_fundamental
    returns = [0.0]
    rows = []
    for t in range(cfg.time_steps):
        log_f_prev = math.log(max(fundamental, 1e-6))
        shock = cfg.fundamental_vol * shocks[t]
        fundamental = float(np.exp(log_f_prev + cfg.fundamental_reversion * (log_anchor - log_f_prev) + shock))
        trend = float(np.array(returns[-cfg.trend_window:], dtype=np.float64).mean())
        recent = np.array(returns[-cfg.vol_window:], dtype=np.float64)
        volatility = float(np.std(recent)) if len(recent) > 1 else 0.0
        log_mispricing = math.log(max(fundamental, 1e-6) / max(price, 1e-6))

        score = np.where(is_fund, cfg.fund_score_coef * log_mispricing, cfg.chart_score_coef * trend) + noise_z[t]
        buy = np.where(is_noise, noise_buy[t], score > buy_thr)
        sell = np.where(is_noise, noise_sell[t], ~buy & (score < sell_thr))
        requested = np.where(buy, trade_size, np.where(sell, -trade_size, 0))

        affordable = np.trunc(cash // max(price, 1e-6)).astype(np.int64)
        feasible_buy = np.minimum(np.minimum(requested, affordable), cfg.max_inventory - inventory)
        feasible_sell = -np.minimum(-requested, inventory)
        orders = np.where(requested > 0, feasible_buy, np.where(requested < 0, feasible_sell, requested))

        agg_demand = int(orders.sum())
        prev_price = price
        price = float(np.exp(math.log(max(price, 1e-6)) + cfg.impact_strength * (agg_demand / max(n, 1))))
        realized_return = float(math.log(max(price, 1e-6) / max(prev_price, 1e-6)))
        inventory = inventory + orders
        cash = cash - orders * prev_price
        wealth = cash + inventory * price
        returns.append(realized_return)
        rows.append({
            "run": cfg.seed,
            "time": t,
            "price": price,
            "prev_price": prev_price,
            "return": realized_return,
            "trend": trend,
            "volatility": volatility,
            "fundamental": fundamental,
            "mispricing": fundamental - price,
            "aggregate_signed_demand": agg_demand,
            **{f"demand_{cls}": int(orders[masks[cls]].sum()) for cls in CLASS_NAMES},
            **{f"avg_inventory_{cls}": _safe_masked_mean(inventory, masks[cls]) for cls in CLASS_NAMES},
            **{f"avg_wealth_{cls}": _safe_masked_mean(wealth, masks[cls]) for cls in CLASS_NAMES},
            "total_volume": int(np.abs(orders).sum()),
        })
    return pd.DataFrame(rows)


def check_fast_sim(config_dict: dict) -> None:
    config = MarketConfig(**config_dict)
    _, reference = ChiarellaMarketABM(MarketConfig(**config_dict)).simulate()
    fast = simulate_macro(config, *draw_random_streams(config))
    for col in fast.columns:
        diff = np.abs(fast[col].to_numpy(dtype=float) - reference[col].to_numpy(dtype=float)).max()
        print(f"  {col:<24s} max |fast - ABM1| = {diff:.3e}")


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #

def split_masks(macro: pd.DataFrame, args_run) -> dict[str, np.ndarray]:
    """Boolean masks over the time steps of one run, as split_by_time does it."""
    n_steps = len(macro)
    drop = max(args_run.drop_initial_steps, 0)
    train_end, val_end = _time_boundaries(n_steps - drop, args_run.train_frac, args_run.val_frac)
    idx = np.arange(n_steps) - drop
    return {
        "train": (idx >= 0) & (idx < train_end),
        "val": (idx >= train_end) & (idx < val_end),
        "test": idx >= val_end,
    }


def _series(macro: pd.DataFrame, name: str) -> np.ndarray:
    values = macro[name].to_numpy(dtype=float)
    return np.log(values) if name == "price" else values


def _acf1(x: np.ndarray) -> float:
    x = x - x.mean()
    denom = float(np.dot(x, x))
    return float(np.dot(x[1:], x[:-1]) / denom) if denom > 0 else 0.0


def macro_moments(macro: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    seg = macro[mask]
    r = seg["return"].to_numpy(dtype=float)
    log_mis = np.log(seg["fundamental"].to_numpy(dtype=float) / seg["price"].to_numpy(dtype=float))
    return np.array([
        r.mean(),
        r.std(),
        float(kurtosis(r)) if r.std() > 0 else 0.0,
        _acf1(r),
        _acf1(np.abs(r)),
        np.abs(log_mis).mean(),
        seg["total_volume"].mean(),
        seg["demand_fundamentalist"].std(),
        seg["demand_chartist"].std(),
    ])


class Objective:
    """Loss of an ABM1 parameter vector against the ABM2 runs on the fit segment."""

    def __init__(self, base_config: dict, param_names, targets_macro, streams, masks, loss, targets, fit_split):
        self.base_config = base_config
        self.param_names = list(param_names)
        self.targets_macro = targets_macro
        self.streams = streams
        self.masks = masks
        self.loss = loss
        self.targets = targets
        self.fit_split = fit_split
        fit = {run: m[fit_split] for run, m in masks.items()}
        if loss == "path":
            self.scale = {
                name: max(float(np.var(np.concatenate(
                    [_series(targets_macro[run], name)[fit[run]] for run in targets_macro]
                ))), 1e-12)
                for name in targets
            }
        else:
            moments = np.stack([macro_moments(targets_macro[run], fit[run]) for run in targets_macro])
            self.target_moments = moments.mean(axis=0)
            self.moment_scale = np.maximum(moments.std(axis=0), 1e-3 * np.abs(self.target_moments) + 1e-12)

    def config_for(self, params: dict, run_seed: int) -> MarketConfig:
        return MarketConfig(**{**self.base_config, **params, "seed": run_seed})

    def simulate(self, params: dict) -> dict[int, pd.DataFrame]:
        return {
            run: simulate_macro(self.config_for(params, self.streams[run][0]), *self.streams[run][1:])
            for run in self.targets_macro
        }

    def split_loss(self, sims: dict[int, pd.DataFrame], split: str) -> float:
        if self.loss == "path":
            per_run = [
                sum(
                    float(np.mean((_series(sims[run], name) - _series(target, name))[self.masks[run][split]] ** 2))
                    / self.scale[name]
                    for name in self.targets
                )
                for run, target in self.targets_macro.items()
            ]
            return float(np.mean(per_run))
        sim_moments = np.stack([macro_moments(sims[run], self.masks[run][split]) for run in sims]).mean(axis=0)
        target_moments = np.stack(
            [macro_moments(t, self.masks[run][split]) for run, t in self.targets_macro.items()]
        ).mean(axis=0)
        return float(np.mean(((sim_moments - target_moments) / self.moment_scale) ** 2))

    def __call__(self, params: dict) -> float:
        return self.split_loss(self.simulate(params), self.fit_split)


# Worker-process state: the objective (with the random streams) is sent once.
_OBJECTIVE: Objective | None = None
_BOUNDS: np.ndarray | None = None


def _init_worker(objective: Objective, bounds: np.ndarray) -> None:
    global _OBJECTIVE, _BOUNDS
    _OBJECTIVE, _BOUNDS = objective, bounds


def _to_params(u: np.ndarray) -> dict:
    """Unit-cube point -> parameter dict (clipped to the bounds)."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    values = _BOUNDS[:, 0] + u * (_BOUNDS[:, 1] - _BOUNDS[:, 0])
    return dict(zip(_OBJECTIVE.param_names, values.tolist()))


def _eval_point(u: np.ndarray) -> tuple[dict, float]:
    params = _to_params(u)
    return params, _OBJECTIVE(params)


def _local_search(u0: np.ndarray, maxiter: int) -> list[tuple[dict, float]]:
    trace = []

    def f(u):
        params, loss = _eval_point(u)
        trace.append((params, loss))
        return loss

    minimize(f, u0, method="Nelder-Mead",
             options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-7, "initial_simplex": _simplex(u0)})
    return trace


def _simplex(u0: np.ndarray, step: float = 0.05) -> np.ndarray:
    points = [u0]
    for i in range(len(u0)):
        p = u0.copy()
        p[i] = p[i] + step if p[i] + step <= 1.0 else p[i] - step
        points.append(p)
    return np.array(points)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def abm2_equivalent_params(args_run) -> dict:
    """ABM2 parameters expressed as ABM1 parameters, where an exact equivalent exists.

    Fundamentalists and noise traders follow the same rule in both ABMs. The ABM2
    chartist rule 2 (--opposite_chartist_rule) is ABM1's with coefficient
    -chart_score_coef; rule 1 (quadratic) has no ABM1 equivalent. With --abm2_logit
    neither fundamentalists nor chartists have one.
    """
    if getattr(args_run, "abm2_logit", False) or getattr(args_run, "abm2_state_thresholds", False):
        return {
            "noise_buy_prob": args_run.noise_buy_prob,
            "noise_sell_prob": args_run.noise_sell_prob,
            "impact_strength": args_run.impact_strength,
        }
    equivalent = {
        "fund_score_coef": args_run.fund_score_coef,
        "fund_buy_threshold": args_run.fund_buy_threshold_ABM2,
        "fund_sell_threshold": args_run.fund_sell_threshold_ABM2,
        "noise_buy_prob": args_run.noise_buy_prob,
        "noise_sell_prob": args_run.noise_sell_prob,
        "impact_strength": args_run.impact_strength,
    }
    if args_run.opposite_chartist_rule:
        equivalent.update({
            "chart_score_coef": -args_run.chart_score_coef,
            "chart_buy_threshold": args_run.chart_buy_threshold_ABM1,
            "chart_sell_threshold": args_run.chart_sell_threshold_ABM1,
        })
    return equivalent


def plot_price_paths(targets_macro, sims_by_label, masks, outpath, n_runs):
    runs = sorted(targets_macro)[:n_runs]
    fig, axes = plt.subplots(len(runs), 1, figsize=(11, 3 * len(runs)), squeeze=False)
    for ax, run in zip(axes[:, 0], runs):
        target = targets_macro[run]
        ax.plot(target["time"], target["price"], color="black", linewidth=2, label="ABM2 (target)")
        for label, sims in sims_by_label.items():
            ax.plot(sims[run]["time"], sims[run]["price"], linewidth=1.3, label=label)
        for split, color in (("val", "tab:orange"), ("test", "tab:red")):
            times = target["time"].to_numpy()[masks[run][split]]
            if len(times):
                ax.axvspan(times[0], times[-1], color=color, alpha=0.08, label=f"{split} segment")
        ax.set_title(f"Run {run}")
        ax.set_ylabel("Price")
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].set_xlabel("Time")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(history: pd.DataFrame, outpath):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for stage, color in (("global", "tab:blue"), ("local", "tab:green")):
        sub = history[history["stage"] == stage]
        ax.scatter(sub.index, sub["loss_fit"], s=4, alpha=0.4, color=color, label=f"{stage} evaluations")
    ax.plot(history.index, history["loss_fit"].cummin(), color="black", label="best so far")
    ax.set_yscale("log")
    ax.set_xlabel("Evaluation")
    ax.set_ylabel("Fit loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def calibrate(args, args_run=None):
    if args_run is None:
        args_run = args_from_parameters_csv(os.path.join(args.base_dir, "metrics", "parameters.csv"))
    target_dir = args.target_data_dir or os.path.join(args.base_dir, "output", "data_weighted")
    out_dir = args.out_dir or os.path.join(args.base_dir, "calibration")
    os.makedirs(out_dir, exist_ok=True)

    base_config = build_standard_market_config(args_run)
    if args.check_fast_sim:
        print("Vectorized ABM1 vs ChiarellaMarketABM:")
        check_fast_sim(base_config)
        return

    bounds_by_name = dict(PARAM_BOUNDS)
    for spec in args.bounds:
        name, lo, hi = spec.split(":")
        bounds_by_name[name] = (float(lo), float(hi))
    bounds = np.array([bounds_by_name[name] for name in args.params], dtype=float)

    targets_macro = {}
    for name in sorted(os.listdir(target_dir)):
        if name.startswith("market_macro_run_"):
            macro = pd.read_csv(os.path.join(target_dir, name)).sort_values("time").reset_index(drop=True)
            targets_macro[int(macro["run"].iloc[0])] = macro
    if not targets_macro:
        raise FileNotFoundError(f"No market_macro_run_*.csv in {target_dir}")
    print(f"ABM2 target: {len(targets_macro)} runs from {target_dir}")

    print("Replaying the random streams of every run …")
    streams = {}
    for run in targets_macro:
        streams[run] = build_streams(base_config, run + args.seed_offset, args.noise_offset)
    masks = {run: split_masks(macro, args_run) for run, macro in targets_macro.items()}

    objective = Objective(base_config, args.params, targets_macro, streams, masks, args.loss, args.targets, args.fit_split)
    _init_worker(objective, bounds)
    abm1_params = {name: base_config[name] for name in args.params}
    abm2_params = abm2_equivalent_params(args_run)

    history = []
    start = time.time()
    n_workers = max(1, args.workers)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker, initargs=(objective, bounds),
    ) as pool:
        print(f"Global stage: {args.n_global} Latin hypercube samples ({n_workers} processes) …")
        samples = qmc.LatinHypercube(d=len(args.params), seed=args.seed).random(args.n_global)
        u_abm1 = (np.array([abm1_params[k] for k in args.params]) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        samples = np.vstack([np.clip(u_abm1, 0.0, 1.0), samples])
        for params, loss in pool.map(_eval_point, samples, chunksize=8):
            history.append({"stage": "global", **params, "loss_fit": loss})
        print(f"  best global {args.fit_split} loss = {min(h['loss_fit'] for h in history):.6g}")

        order = np.argsort([h["loss_fit"] for h in history])[: args.n_local]
        print(f"Local stage: Nelder-Mead from the {len(order)} best points …")
        for trace in pool.map(_local_search, samples[order], [args.local_maxiter] * len(order)):
            history.extend({"stage": "local", **params, "loss_fit": loss} for params, loss in trace)
    print(f"Search done: {len(history)} evaluations in {time.time() - start:.1f}s")

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(out_dir, "calibration_history.csv"), index_label="evaluation")
    best = history_df.loc[history_df["loss_fit"].idxmin()]
    best_params = {name: float(best[name]) for name in args.params}

    candidates = {"ABM1 initial": abm1_params, "ABM1 calibrated": best_params}
    abm2_known = {k: abm2_params[k] for k in args.params if k in abm2_params}
    if len(abm2_known) == len(args.params):
        candidates["ABM1 with ABM2 parameters"] = abm2_known

    def split_metrics(obj: Objective, sims: dict) -> dict:
        all_sim = pd.concat(sims.values(), ignore_index=True)
        out = {}
        for split in SPLITS:
            target_split = pd.concat([t[masks[run][split]] for run, t in targets_macro.items()], ignore_index=True)
            pred = all_sim.merge(target_split[["run", "time"]], on=["run", "time"])
            out[split] = {
                "loss": obj.split_loss(sims, split),
                **macro_comparison_metrics(target_split, pred[["run", "time", *MACRO_COMPARISON_COLUMNS]]),
            }
        return out

    eval_objectives = []
    for offset in args.eval_noise_offsets:
        eval_streams = {run: build_streams(base_config, run + args.seed_offset, offset) for run in targets_macro}
        eval_objectives.append(
            Objective(base_config, args.params, targets_macro, eval_streams, masks, args.loss, args.targets,
                      args.fit_split)
        )

    sims_by_label, evaluation = {}, {}
    for label, params in candidates.items():
        sims = objective.simulate(params)
        sims_by_label[label] = sims
        evaluation[label] = {"params": params, **split_metrics(objective, sims)}
        if eval_objectives:
            reps = [split_metrics(obj, obj.simulate(params)) for obj in eval_objectives]
            evaluation[label]["independent_noise"] = {
                split: {key: float(np.mean([r[split][key] for r in reps])) for key in reps[0][split]}
                for split in SPLITS
            }
    calibrated_macro = pd.concat(sims_by_label["ABM1 calibrated"].values(), ignore_index=True)
    calibrated_macro.to_csv(os.path.join(out_dir, "calibrated_abm1_macro.csv"), index=False)

    print(f"\n{'parameter':<22s}{'ABM1 initial':>14s}{'calibrated':>14s}{'ABM2':>14s}")
    for name in args.params:
        abm2 = abm2_params.get(name)
        abm2_str = f"{abm2:14.4f}" if abm2 is not None else f"{'n/a':>14s}"
        print(f"{name:<22s}{abm1_params[name]:14.4f}{best_params[name]:14.4f}{abm2_str}")
    print()
    for label, ev in evaluation.items():
        print(f"{label:<28s}" + "  ".join(
            f"{split}: loss={ev[split]['loss']:.5f} price_mae={ev[split].get('price_mae', float('nan')):.3f}"
            for split in SPLITS
        ))
        if "independent_noise" in ev:
            ind = ev["independent_noise"]
            print(f"{'  (independent noise, mean)':<28s}" + "  ".join(
                f"{split}: loss={ind[split]['loss']:.5f} price_mae={ind[split].get('price_mae', float('nan')):.3f}"
                for split in SPLITS
            ))

    result = {
        "abm1_model": "ChiarellaMarketModel",
        "target_model": "ChiarellaMarketModelPiecewise",
        "target_data_dir": target_dir,
        "abm2_chartist_rule": (
            "logit (no thresholds): lagged-fundamental bell rule / trend-then-contrarian rule"
            if getattr(args_run, "abm2_logit", False)
            else "state-dependent thresholds: lagged fundamental + volatility band / mispricing-gated trend"
            if getattr(args_run, "abm2_state_thresholds", False)
            else "linear, -chart_score_coef * trend" if args_run.opposite_chartist_rule
            else "take-profit trend demand beta*m*(1-(m/m*)^2) (no ABM1 equivalent)"
            if getattr(args_run, "trend_takeprofit_mstar", 0.0) > 0.0
            else "quadratic trend demand (no exact ABM1 equivalent)"
        ),
        "calibrated_params": args.params,
        "bounds": {name: list(bounds_by_name[name]) for name in args.params},
        "loss": args.loss,
        "fit_split": args.fit_split,
        "targets": args.targets if args.loss == "path" else "moments",
        "seed_offset": args.seed_offset,
        "noise_offset": args.noise_offset,
        "eval_noise_offsets": args.eval_noise_offsets,
        "n_evaluations": len(history),
        "abm1_initial_params": abm1_params,
        "best_params": best_params,
        "abm2_equivalent_params": {k: abm2_params.get(k) for k in args.params},
        "abm2_true_params": build_weighted_true_params(args_run),
        "evaluation": evaluation,
    }
    with open(os.path.join(out_dir, "calibration_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    plot_price_paths(targets_macro, sims_by_label, masks,
                     os.path.join(out_dir, "calibration_price_paths.png"), args.n_plot_runs)
    plot_convergence(history_df, os.path.join(out_dir, "calibration_convergence.png"))
    print(f"\nOutputs written to {out_dir}/")


if __name__ == "__main__":
    calibrate(get_args())
