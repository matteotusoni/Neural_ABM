"""
Real-data macro study: MacroOnly vs Finetuned on real stock prices.

Same macro stage as run_chiarella.py, but the macro target is the price path of
ONE real stock instead of ABM2 (default: the Yahoo Finance daily closes written
by download_yahoo.py; DowJones.csv minute mid prices also work). For every (stock, seed, model,
lr) job the micro-pretrained ABM1 ensemble saved in <pretrained_root>/market_<seed>
is loaded; Finetuned starts from it, MacroOnly reinitializes the fundamentalist
and chartist MLPs (exactly as in run_chiarella.py). Only the price path is used.

Data preparation (per stock):
  - prices -> bar closes (last valid quote of each --freq bar),
  - rebased so the first close equals the ABM initial price (100),
  - target = closes 1..T (close 0 is the simulator's initial price),
  - exogenous fundamental = causal EWMA of past closes (lagged one day), since
    real data has no observable fundamental,
  - chronological train / val / test split with the run_chiarella.py fractions.

Evaluation is the same closed-loop autonomous rollout from the initial state as
run_chiarella.py. Each job writes one JSON (metrics + test-period prediction path).

    python src/Chiarella/sp500/real_stock_study.py --seeds 0 1 2 3 4 --lrs 1e-2 1e-3 1e-4
"""
import argparse
import json
import math
import os
import sys
import random
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ABMs.Chiarella.ChiarellaMarketModelPiecewise import MarketPiecewiseConfig
from Chiarella.sp500.data_paths import DATA_DIR
from Chiarella.models import MarketMLPEnsemble
from Chiarella.models.mlp import set_chartist_features
from Chiarella.models.diff_sim import make_diff_sim_from_config
from Chiarella.utilities.data_reader import FEATURE_COLUMNS, _time_boundaries
from Chiarella.utilities.train_diff import (
    evaluate_diff_sim,
    simulate_full_run,
    train_diff_sim,
    _split_bounds,
)
from Chiarella.utilities.utilities import (
    args_from_parameters_csv,
    build_weighted_market_config,
)

MODELS = ["MacroOnly", "Finetuned", "Pretrained"]


def load_closes(csv_path: str, freq: str = "1D") -> pd.DataFrame:
    """Wide frame (date x ticker) of bar closes = last valid price in each bar."""
    df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date")
    mid = [c for c in df.columns if c.endswith("_mid_price")]
    if mid:
        df = df[mid].rename(columns=lambda c: c[: -len("_mid_price")])
    closes = df.resample(freq).last().dropna(how="all")
    return closes.ffill().bfill()


def stock_series(closes: pd.DataFrame, ticker: str, initial_price: float, ewma_span: float,
                 rescale_band=None):
    """
    Rebased price path p_0..p_T and lagged-EWMA fundamental for steps 1..T.

    rescale_band = (lo, hi): log returns are shrunk by a per-stock factor
    s <= 1 so the whole path stays in [lo, hi] (inside the simulator's reachable
    band), keeping p_0 = initial_price:  log p' = log p_0 + s (log p - log p_0).
    The shape of the path is unchanged, only its amplitude. Returns s as well.
    """
    p = closes[ticker].to_numpy(np.float64)
    lr = np.log(p / p[0])
    scale = 1.0
    if rescale_band is not None:
        lo, hi = rescale_band
        up, down = lr.max(), -lr.min()
        caps = [np.log(hi / initial_price) / up if up > 0 else np.inf,
                np.log(initial_price / lo) / down if down > 0 else np.inf]
        scale = float(min(1.0, *caps))
    p = initial_price * np.exp(scale * lr)
    ewma = pd.Series(p).ewm(span=ewma_span, adjust=False).mean().to_numpy()
    # step t (producing p_t) sees the EWMA of p_0..p_{t-1}
    fundamental = ewma[:-1]
    return p, fundamental, closes.index, scale


def build_stock_trajectory(p, fundamental, device, drop_initial_steps, train_frac, val_frac):
    target = p[1:]
    T = len(target)
    train_end_local, val_end_local = _time_boundaries(max(T - drop_initial_steps, 0), train_frac, val_frac)
    return {
        "run": 0,
        "drop_initial_steps": min(drop_initial_steps, T),
        "train_end": min(drop_initial_steps + train_end_local, T),
        "val_end": min(drop_initial_steps + val_end_local, T),
        "log_price": torch.tensor(np.log(target), dtype=torch.float32, device=device),
        "log_fundamental": torch.tensor(np.log(fundamental), dtype=torch.float32, device=device),
    }


def rollout_prices(traj, sim, cfg, hard: bool) -> np.ndarray:
    """Closed-loop predicted prices p_1..p_T from the initial state."""
    T = int(traj["log_price"].shape[0])
    states, _ = simulate_full_run(traj, sim, cfg, up_to_idx=T, hard=hard)
    return np.array([float(s.log_price.exp()) for s in states[1:]])


def rollout_traders(traj, sim, cfg) -> dict:
    """
    Per-step trader behaviour along the soft closed-loop rollout from the initial
    state. Class order fundamentalist, chartist, noise; action order sell, hold, buy.
    Includes the market features the agents see (trend, log mispricing) so the
    learned behavioural rules can be read off the rollout.
    """
    T = int(traj["log_price"].shape[0])
    _, auxs = simulate_full_run(traj, sim, cfg, up_to_idx=T, hard=False)
    cid = sim.class_id
    out = {"trend": [], "log_mispricing": [], "probs": [], "demand": [], "inventory": [], "wealth": []}
    for a in auxs:
        out["trend"].append(float(a["x"][0, 3]))
        out["log_mispricing"].append(float(a["x"][0, 7]))
        out["probs"].append([a["probs"][cid == c].mean(0).tolist() for c in range(3)])
        out["demand"].append(a["class_demand"].tolist())
        out["inventory"].append(a["class_inventory_next"].tolist())
        out["wealth"].append(a["class_wealth_next"].tolist())
    return out


def split_metrics(true, pred, start, end, prefix):
    t, q = true[start:end], pred[start:end]
    return {
        f"{prefix}_price_mae": float(np.mean(np.abs(t - q))),
        f"{prefix}_price_rmse": float(np.sqrt(np.mean((t - q) ** 2))),
        f"{prefix}_logprice_mse": float(np.mean((np.log(t) - np.log(q)) ** 2)),
        f"{prefix}_return_std_model": float(np.std(np.diff(np.log(q)))) if len(q) > 1 else float("nan"),
    }


def build_sim(args, model_state, model_name, cfg, device):
    sim = make_diff_sim_from_config(
        cfg, device, hidden_dim=args.hidden_dim,
        fund_fixed=args.fund_fixed, freeze_non_chartist=args.freeze_fund_noise,
        integer_shares=getattr(args, "sim_integer_shares", False),
    )
    sim.rule_ensemble.load_state_dict(model_state, strict=False)
    scale = getattr(args, "finetune_logit_scale", 1.0)
    if model_name == "Finetuned" and scale != 1.0:
        # same as run_chiarella.py: unsaturate the warm-started chartist softmax before finetuning
        with torch.no_grad():
            sim.rule_ensemble.chartist_mlp.action_net[-1].weight.mul_(scale)
            sim.rule_ensemble.chartist_mlp.action_net[-1].bias.mul_(scale)
    if model_name == "MacroOnly":
        reinit_targets = [sim.rule_ensemble.chartist_mlp]
        if not (args.fund_fixed or args.freeze_fund_noise):
            reinit_targets.append(sim.rule_ensemble.fundamentalist_mlp)
        for reinit_mlp in reinit_targets:
            for p in reinit_mlp.parameters():
                if p.dim() >= 2:
                    nn.init.xavier_uniform_(p)
                else:
                    nn.init.zeros_(p)
    return sim


def run_job(job):
    ticker, seed, model_name, lr, opts = job
    lr_tag = "na" if model_name == "Pretrained" else f"{lr:g}"
    out_path = os.path.join(opts["out_root"], "jobs", ticker, f"seed{seed}_{model_name.lower()}_lr{lr_tag}.json")
    if os.path.exists(out_path):
        return out_path, "cached"
    torch.set_num_threads(1)
    device = torch.device("cpu")
    base = os.path.join(opts["pretrained_root"], f"market_{seed}")
    t_start = time.time()
    try:
        args = args_from_parameters_csv(os.path.join(base, "metrics", "parameters.csv"))
        set_chartist_features(getattr(args, "chartist_features", "all"))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        closes = load_closes(opts["csv"], opts["freq"])
        p, fundamental, dates, price_scale = stock_series(
            closes, ticker, args.initial_price, opts["ewma_span"], opts.get("rescale_band"))
        traj = build_stock_trajectory(
            p, fundamental, device, args.drop_initial_steps, args.train_frac, args.val_frac,
        )

        model = MarketMLPEnsemble(input_dim=len(FEATURE_COLUMNS), hidden_dim=args.hidden_dim).to(device)
        model.load_state_dict(torch.load(os.path.join(base, "models", "market_rule_model.pt"), map_location=device))
        cfg = MarketPiecewiseConfig(**build_weighted_market_config(args))
        sim = build_sim(args, model.state_dict(), model_name, cfg, device)

        loss_kw = dict(lambda_price=args.lambda_price, lambda_activity=args.lambda_activity)
        result = {"ticker": ticker, "seed": seed, "model": model_name, "lr": None if model_name == "Pretrained" else lr,
                  "freq": opts["freq"], "ewma_span": opts["ewma_span"], "epochs": opts["epochs"],
                  "rescale_band": opts.get("rescale_band"), "price_scale": price_scale}
        if model_name != "Pretrained":
            sim, history, best_val = train_diff_sim(
                [traj], sim, cfg, n_epochs=opts["epochs"], lr=lr,
                rollout_steps=args.diff_rollout_steps,
                rollout_curriculum=getattr(args, "diff_rollout_curriculum", None),
                **loss_kw,
            )
            result.update({"best_val_loss": best_val, "history": history})

        for split, label in (("test", "test"), ("val", "validation")):
            ev = evaluate_diff_sim([traj], sim, cfg, split=split, **loss_kw)
            result.update({f"{label}_{k}": v for k, v in ev.items()})

        true = p[1:]
        soft = rollout_prices(traj, sim, cfg, hard=False)
        hard = np.stack([rollout_prices(traj, sim, cfg, hard=True) for _ in range(opts["n_hard"])])
        for split, label in (("test", "test"), ("val", "validation")):
            start, end = _split_bounds(traj, split)
            result.update(split_metrics(true, soft, start, end, f"{label}_soft"))
            hard_m = [split_metrics(true, h, start, end, label) for h in hard]
            for k in hard_m[0]:
                result[f"{k}"] = float(np.mean([m[k] for m in hard_m]))

        result["split_idx"] = {s: list(_split_bounds(traj, s)) for s in ("train", "val", "test")}
        result["path"] = {
            "date": [str(d.date()) for d in dates[1:]],
            "true": true.tolist(),
            "fundamental": fundamental.tolist(),
            "soft": soft.tolist(),
            "hard_mean": hard.mean(0).tolist(),
        }
        if opts.get("save_traders"):
            result["traders"] = rollout_traders(traj, sim, cfg)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            torch.save(sim.rule_ensemble.state_dict(), out_path[: -len(".json")] + "_rule_model.pt")
        result["status"] = "ok"
    except Exception:
        result = {"ticker": ticker, "seed": seed, "model": model_name, "lr": lr,
                  "status": "error", "error": traceback.format_exc()}
    result["elapsed_s"] = time.time() - t_start

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, default=float)
    return out_path, result["status"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "yahoo_sp500_2026/closes.csv"))
    parser.add_argument("--pretrained_root", default="results",
                        help="Experiment folder holding market_<seed>/models/market_rule_model.pt")
    parser.add_argument("--tickers", nargs="+", default=None, help="Default: all stocks in the CSV")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(15)))
    parser.add_argument("--lrs", nargs="+", type=float, default=[1e-2, 1e-3, 1e-4])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--freq", default="1D", help="Bar size for the price path (pandas offset)")
    parser.add_argument("--ewma_span", type=float, default=20.0,
                        help="Span (in bars) of the lagged EWMA used as exogenous fundamental")
    parser.add_argument("--epochs", type=int, default=300,
                        help="One trajectory gives ~1/20 of the ABM windows per epoch, so more epochs")
    parser.add_argument("--n_hard", type=int, default=20, help="Sampled hard-action rollouts averaged for the MAE")
    parser.add_argument("--out_root", default="real_stock_study")
    parser.add_argument("--workers", type=int, default=100)
    parser.add_argument("--rescale_band", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                        help="Shrink each stock's log returns so its path stays in [LO, HI] (e.g. 80 125)")
    parser.add_argument("--save_traders", action="store_true",
                        help="Also store per-step class action probabilities/demand/inventory and the trained rule model")
    parser.add_argument("--selected_csv", default=None,
                        help="selected.csv from real_stock_plots.py: run only the validation-selected lr per (ticker, model)")
    args = parser.parse_args()

    tickers = args.tickers or load_closes(args.csv, args.freq).columns.tolist()
    opts = {k: getattr(args, k) for k in
            ("csv", "pretrained_root", "freq", "ewma_span", "epochs", "n_hard", "out_root", "save_traders",
             "rescale_band")}
    chosen_lr = None
    if args.selected_csv:
        sel = pd.read_csv(args.selected_csv)
        chosen_lr = sel.dropna(subset=["lr"]).groupby(["ticker", "model"])["lr"].first().to_dict()
    jobs = []
    for ticker in tickers:
        for seed in args.seeds:
            for model in args.models:
                lrs = [math.nan] if model == "Pretrained" else args.lrs
                if chosen_lr is not None and model != "Pretrained":
                    if (ticker, model) not in chosen_lr:
                        continue
                    lrs = [chosen_lr[(ticker, model)]]
                for lr in lrs:
                    jobs.append((ticker, seed, model, lr, opts))
    print(f"{len(jobs)} jobs on {args.workers} workers")
    with get_context("spawn").Pool(args.workers) as pool:
        for i, (path, status) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {status:6s} {path}", flush=True)


if __name__ == "__main__":
    main()
