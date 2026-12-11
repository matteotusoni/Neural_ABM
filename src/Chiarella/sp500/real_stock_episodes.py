"""Train and evaluate the Chiarella policies on the S&P 500 episodes in Appendix D.

For each stock, use the last 25 non-overlapping 50-day episodes and rebase prices to 100.
The paper uses the relative earnings yield as the log-mispricing signal. Rollouts fix the
fundamental at their starting value and use agent states filtered along observed prices.
The policy trained on simulated micro data supplies the pretrained and M2M initializations.

    python src/Chiarella/sp500/real_stock_episodes.py --tickers NVDA JPM --seeds 0 1 2
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ABMs.Chiarella.ChiarellaMarketModelPiecewise import MarketPiecewiseConfig
from Chiarella.sp500.data_paths import DATA_DIR
from Chiarella.sp500.download_yahoo import download_prices_and_volumes, write_csv
from Chiarella.models import MarketMLPEnsemble
from Chiarella.models.mlp import set_chartist_features
from Chiarella.models.diff_sim import make_initial_state
from Chiarella.utilities.data_reader import FEATURE_COLUMNS, _time_boundaries
from Chiarella.utilities.train_diff import (
    MACRO_LR_MIN_FACTOR,
    _split_bounds,
    _true_state_at,
    train_epoch_chained_macro_only,
)
from Chiarella.utilities.utilities import (
    args_from_parameters_csv,
    build_weighted_market_config,
)
from Chiarella.sp500.real_stock_study import build_sim

MODELS = ["Pretrained", "Finetuned", "MacroOnly"]
PAPER_TICKERS = [
    "AAPL", "ABBV", "AMD", "AMZN", "AVGO", "COST", "CSCO", "CVX", "GOOGL",
    "INTC", "JNJ", "JPM", "LLY", "MA", "META", "MSFT", "MU", "NVDA",
]
PAPER_START = "2021-01-01"
PAPER_END = "2026-11-14"  # Exclusive; the snapshot ends on 2026-11-13.
PAPER_ABM_MISP_STD = 0.037
PAPER_MACROONLY_LR = 3e-3
EP_LEN = 50
I_TREND, I_MISP = FEATURE_COLUMNS.index("trend"), FEATURE_COLUMNS.index("log_mispricing")


def slow_log_mispricing(closes: pd.Series, span: float) -> pd.Series:
    """log(EWMA_span / p) on the FULL close history (causal: EWMA at day k uses closes up to k).
    Computed before the series is cut into episodes, so it is not reset at every episode."""
    ewma = closes.ewm(span=span, adjust=False).mean()
    return np.log(ewma / closes)


@lru_cache(maxsize=3)
def read_stock_table(path):
    return pd.read_csv(path, index_col=0, parse_dates=True)


def validate_stock_coverage(table, windows, source):
    for ticker, days in windows.items():
        if ticker not in table or not np.isfinite(table[ticker].reindex(days)).all():
            raise ValueError(f"{source}: missing data for {ticker} in the selected episodes")


def prepare_stock_data(data_dir, pe_csv, tickers, n_episodes, use_volume, use_pe):
    """Prepare missing inputs once before starting workers, preserving existing CSVs."""
    closes_path = Path(data_dir) / "closes.csv"
    volumes_path = Path(data_dir) / "volumes.csv"
    pe_path = Path(pe_csv)
    closes_missing = not closes_path.is_file()
    volumes_missing = use_volume and not volumes_path.is_file()
    closes = None if closes_missing else read_stock_table(closes_path)
    if closes_missing or volumes_missing:
        universe = list(dict.fromkeys(PAPER_TICKERS + tickers)) if closes_missing else closes.columns.tolist()
        print(f"Downloading Yahoo Finance prices and volumes for {len(universe)} stocks", flush=True)
        downloaded_closes, downloaded_volumes = download_prices_and_volumes(universe, PAPER_START, PAPER_END)
        if closes_missing:
            closes = downloaded_closes

    n_days = n_episodes * EP_LEN + 1
    windows = {}
    for ticker in tickers:
        if ticker not in closes:
            raise ValueError(f"{closes_path}: missing closing prices for {ticker}")
        dates = closes[ticker].dropna().index
        if len(dates) < n_days:
            raise ValueError(f"{ticker}: {len(dates)} closes, need {n_days}")
        windows[ticker] = dates[-n_days:]
    validate_stock_coverage(closes, windows, "Closing prices")
    if use_volume:
        volumes = downloaded_volumes.reindex(closes.index) if volumes_missing else read_stock_table(volumes_path)
        validate_stock_coverage(volumes, windows, "Trading volumes")
        if volumes_missing:
            write_csv(volumes, volumes_path)
    if closes_missing:
        write_csv(closes, closes_path)
    if use_pe:
        if pe_path.is_file():
            relative_yield = read_stock_table(pe_path)
            validate_stock_coverage(relative_yield, windows, "Relative earnings yield")
        else:
            from Chiarella.sp500.pe_fundamental import build_earnings_tables

            reference = [ticker for ticker in dict.fromkeys(PAPER_TICKERS + tickers) if ticker in closes]
            print(f"Building relative earnings yield from SEC EDGAR for {len(reference)} stocks", flush=True)
            relative_yield, _, _, _ = build_earnings_tables(closes[reference], pe_path.parent / "raw")
            missing = [ticker for ticker in reference if ticker not in relative_yield]
            if missing:
                raise ValueError(f"SEC EDGAR returned insufficient earnings data for {', '.join(missing)}")
            validate_stock_coverage(relative_yield, windows, "Relative earnings yield")
            write_csv(relative_yield, pe_path)

    inputs = [closes_path, *([volumes_path] if use_volume else []), *([pe_path] if use_pe else [])]
    digests = []
    for path in inputs:
        with path.open("rb") as handle:
            digests.append(hashlib.file_digest(handle, "sha256").hexdigest())
    return digests


def load_stock(data_dir: str, ticker: str, n_episodes: int, slow_span: float = 200.0):
    closes = read_stock_table(os.path.join(data_dir, "closes.csv"))[ticker].dropna()
    slow_misp = slow_log_mispricing(closes, slow_span)
    vol_path = os.path.join(data_dir, "volumes.csv")
    volumes = (read_stock_table(vol_path)[ticker].reindex(closes.index)
               if os.path.exists(vol_path) else None)
    n = n_episodes * EP_LEN + 1
    if len(closes) < n:
        raise ValueError(f"{ticker}: {len(closes)} closes, need {n}")
    closes = closes.iloc[-n:]
    volumes = volumes.iloc[-n:] if volumes is not None else None
    return closes, volumes, slow_misp.iloc[-n:]


def episode_bounds(drop: int, train_frac: float, val_frac: float):
    train_end, val_end = _time_boundaries(EP_LEN - drop, train_frac, val_frac)
    return drop, drop + train_end, drop + val_end


def build_episodes(closes, volumes, cfg_args, band, ewma_span, abm_volume, device, use_volume=True,
                   fundamental_mode="ewma", slow_misp=None, abm_misp_std=PAPER_ABM_MISP_STD):
    """One trajectory dict per 50-day episode, in the layout of build_trajectories_from_micro_macro.

    fundamental_mode:
      ewma  causal EWMA (span ewma_span) of the episode's rebased closes, restarted at F_0 = p_0,
      slow  slow EWMA computed on the full close history (slow_misp = log(EWMA/p) per day),
            its log mispricing shrunk by the same factor as the returns,
      slow_z  slow EWMA mispricing standardized per stock on the TRAIN days only (mean 0) and
            rescaled to the std of log F - log p in the ABM (abm_misp_std), so the fundamentalists
            see a signal with the scale and symmetry of their pretraining data,
      pe    relative earnings yield (EY_stock - median EY, pe_fundamental.py, slow_misp holds it),
            standardized like slow_z: > 0 when the stock is cheaper than the market vs its norm,
      none  F = p (zero mispricing): the value channel is switched off."""
    drop, train_end, val_end = episode_bounds(cfg_args.drop_initial_steps, cfg_args.train_frac, cfg_args.val_frac)
    c = closes.to_numpy(float)
    n_ep = (len(c) - 1) // EP_LEN
    seg = [c[e * EP_LEN: e * EP_LEN + EP_LEN + 1] for e in range(n_ep)]
    lr = [np.log(s / s[0]) for s in seg]
    # per-stock return shrink factor, from train+val days only (index 0..val_end of the targets)
    fit = np.concatenate([l[: val_end + 1] for l in lr])
    lo, hi = band
    p0 = cfg_args.initial_price
    up, down = fit.max(), -fit.min()
    scale = float(min(1.0,
                      math.log(hi / p0) / up if up > 0 else math.inf,
                      math.log(p0 / lo) / down if down > 0 else math.inf))
    vol_ref = None
    if volumes is not None and use_volume:
        v = volumes.to_numpy(float)
        train_days = np.concatenate([v[e * EP_LEN + 1 + drop: e * EP_LEN + 1 + train_end] for e in range(n_ep)])
        vol_ref = float(np.median(train_days))
    alpha = 2.0 / (ewma_span + 1.0)
    dates = closes.index
    if fundamental_mode in ("slow_z", "pe"):
        sm = slow_misp.to_numpy(float)
        train_idx = np.concatenate([np.arange(e * EP_LEN + drop, e * EP_LEN + train_end) for e in range(n_ep)])
        z_mu, z_sd = float(sm[train_idx].mean()), float(sm[train_idx].std())
    trajs = []
    for e in range(n_ep):
        p = p0 * np.exp(scale * lr[e])                   # 51 rebased closes, p[0] = 100
        ewma = np.empty_like(p)
        ewma[0] = p[0]
        for t in range(1, len(p)):
            ewma[t] = alpha * p[t] + (1 - alpha) * ewma[t - 1]
        # step t turns p[t] into p[t+1]; its fundamental uses closes up to p[t]
        if fundamental_mode == "ewma":
            fundamental = ewma[:-1]
        elif fundamental_mode == "slow":
            m = slow_misp.to_numpy(float)[e * EP_LEN: e * EP_LEN + EP_LEN]
            fundamental = p[:-1] * np.exp(scale * m)
        elif fundamental_mode in ("slow_z", "pe"):
            m = slow_misp.to_numpy(float)[e * EP_LEN: e * EP_LEN + EP_LEN]
            fundamental = p[:-1] * np.exp((m - z_mu) / z_sd * abm_misp_std)
        elif fundamental_mode == "none":
            fundamental = p[:-1].copy()
        else:
            raise ValueError(fundamental_mode)
        traj = {
            "run": e,
            "date": [str(d.date()) for d in dates[e * EP_LEN + 1: e * EP_LEN + EP_LEN + 1]],
            "drop_initial_steps": drop, "train_end": train_end, "val_end": val_end,
            "log_price": torch.tensor(np.log(p[1:]), dtype=torch.float32, device=device),
            "log_fundamental": torch.tensor(np.log(fundamental), dtype=torch.float32, device=device),
            "macro": {},
            # the proxy fundamental is computed from observed closes: inside a multi-step rollout
            # only its value at the rollout start is known (else future true prices leak in)
            "freeze_fundamental_in_window": True,
        }
        if vol_ref is not None:
            v = volumes.to_numpy(float)[e * EP_LEN + 1: e * EP_LEN + EP_LEN + 1]
            traj["volume"] = torch.tensor(v / vol_ref * abm_volume, dtype=torch.float32, device=device)
            traj["volume_raw"] = v.tolist()
        trajs.append(traj)
    return trajs, scale, vol_ref


@lru_cache(maxsize=16)
def abm2_volume_median(base: str, drop: int) -> float:
    weighted_dir = os.path.join(base, "output", "data_weighted")
    files = sorted(glob.glob(os.path.join(weighted_dir, "market_macro_run_*.csv")))
    if not files:
        raise FileNotFoundError(f"No ABM2 macro runs in {weighted_dir}")
    data = pd.concat(pd.read_csv(path, usecols=["time", "total_volume"]) for path in files)
    return float(data.loc[data["time"] >= drop, "total_volume"].median())


@torch.no_grad()
def filter_agent_states(trajs, sim, cfg):
    """
    Agents of `sim` trade along the TRUE price path from the episode start (prices forced
    to the real ones after every step). Stores, per step t, the post-trade inventory, cash,
    action and aggregate demand, which _true_state_at reads as the 'true' agent state.
    Also returns the per-step class-mean action probabilities and the observed features.
    """
    was_training = sim.training
    sim.eval()
    rw_len = max(sim.trend_window, sim.vol_window)
    cid = sim.class_id
    recs = []
    for traj in trajs:
        device = traj["log_price"].device
        state = make_initial_state(cfg, device)
        T = traj["log_price"].shape[0]
        log_prev = torch.tensor(math.log(cfg.initial_price), device=device)
        inv, cash, act, agg = [], [], [], []
        probs_c, trend, misp = [], [], []
        for t in range(T):
            nxt, aux = sim.step(state, log_fundamental=traj["log_fundamental"][t], hard=False)
            lp = traj["log_price"][t]
            rw = torch.cat([state.return_window, (lp - state.log_price).unsqueeze(0)])[-rw_len:]
            state = type(nxt)(log_price=lp, log_fundamental=nxt.log_fundamental, inventory=nxt.inventory,
                              cash=nxt.cash, prev_log_price=state.log_price, return_window=rw,
                              prev_agg_demand=nxt.prev_agg_demand, prev_action=nxt.prev_action)
            inv.append(nxt.inventory); cash.append(nxt.cash); act.append(nxt.prev_action); agg.append(nxt.prev_agg_demand)
            pr = aux["probs"]
            probs_c.append(torch.stack([pr[cid == k].mean(0) for k in range(3)]))
            trend.append(aux["x"][0, I_TREND]); misp.append(aux["x"][0, I_MISP])
        traj["inventory"] = torch.stack(inv)
        traj["cash"] = torch.stack(cash)
        traj["actions"] = torch.stack(act)
        traj["aggregate_demand"] = torch.stack(agg)
        recs.append({"probs": torch.stack(probs_c).cpu().numpy(), "trend": torch.stack(trend).cpu().numpy(),
                     "log_mispricing": torch.stack(misp).cpu().numpy(),
                     "class_inventory": torch.stack([traj["inventory"][:, cid == k].mean(1) for k in range(3)], 1).cpu().numpy()})
    sim.train(was_training)
    return recs


def train_filtered(trajs, sim, cfg, n_epochs, lr, curriculum, loss_kw):
    """train_diff_sim (cosine lr, curriculum, best-val checkpoint in the last stage) with
    reseed_from_truth, refreshing the filtered agent state before every epoch."""
    stages = list(curriculum) if curriculum else [5]
    opt = torch.optim.Adam(sim.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * MACRO_LR_MIN_FACTOR)
    best, best_state, hist = math.inf, None, {"train_loss": [], "val_loss": [], "val_price": [], "val_volume": []}
    for epoch in range(n_epochs):
        stage = min(epoch * len(stages) // max(n_epochs, 1), len(stages) - 1)
        if stage > 0 and epoch == -(-stage * n_epochs // len(stages)):
            best, best_state = math.inf, None
        filter_agent_states(trajs, sim, cfg)
        tr, va = train_epoch_chained_macro_only(trajs, sim, cfg, opt, rollout_steps=stages[stage],
                                                reseed_from_truth=True, **loss_kw)
        sched.step()
        e = va.get("loss_total", math.nan)
        hist["train_loss"].append(tr.get("loss_total", math.nan)); hist["val_loss"].append(e)
        hist["val_price"].append(va.get("loss_price", math.nan)); hist["val_volume"].append(va.get("loss_volume", math.nan))
        if math.isfinite(e) and e < best:
            best, best_state = e, copy.deepcopy(sim.state_dict())
    if best_state is not None:
        sim.load_state_dict(best_state)
    return sim, hist, best


@torch.no_grad()
def restarted_eval(trajs, sim, cfg, split, n_samples):
    """Restart from the (true price, filtered agents) state at the split start, roll through
    the split with hard actions. Also one-step-ahead from every day of the split."""
    sim.eval()
    out = {"price_err": [], "price_err_h": {}, "price_err_1step": [], "vol_err": [], "vol_true": [],
           "price_true": [], "paths": [], "shares": []}
    cid = sim.class_id
    for traj in trajs:
        t0, T = _split_bounds(traj, split)
        true = traj["log_price"][t0:T].exp().cpu().numpy()
        vol = traj.get("volume")
        samples, vols, shares = [], [], []
        for _ in range(n_samples):
            st, aux = sim.simulate(_true_state_at(traj, t0, sim, cfg), T - t0,
                                   log_fundamentals=traj["log_fundamental"][t0:t0 + 1].expand(T - t0), hard=True)
            samples.append([float(s.log_price.exp()) for s in st[1:]])
            vols.append([float(a["total_volume"]) for a in aux])
            # realised action shares per class (hard one-hot probs)
            shares.append(np.stack([torch.stack([a["probs"][cid == k].mean(0) for k in range(3)]).cpu().numpy()
                                    for a in aux]))
        samples, vols = np.array(samples), np.array(vols)
        err = np.abs(samples - true[None])
        out["price_err"].append(err.mean(0))
        for h in range(err.shape[1]):
            out["price_err_h"].setdefault(h + 1, []).append(err[:, h].mean())
        out["price_true"].append(true)
        if vol is not None:
            out["vol_err"].append(np.abs(vols - vol[t0:T].cpu().numpy()[None]).mean(0))
            out["vol_true"].append(vol[t0:T].cpu().numpy())
        # one-step-ahead from every day of the split
        one = []
        for t in range(t0, T):
            s1 = []
            for _ in range(n_samples):
                st, _ = sim.simulate(_true_state_at(traj, t, sim, cfg), 1,
                                     log_fundamentals=traj["log_fundamental"][t:t + 1], hard=True)
                s1.append(float(st[1].log_price.exp()))
            one.append(abs(np.mean(s1) - float(traj["log_price"][t].exp())))
        out["price_err_1step"].append(np.array(one))
        out["paths"].append({"run": traj["run"], "t0": t0, "true": true.tolist(), "mean": samples.mean(0).tolist(),
                             "lo": np.percentile(samples, 10, 0).tolist(), "hi": np.percentile(samples, 90, 0).tolist(),
                             "vol_mean": vols.mean(0).tolist(),
                             "vol_true": vol[t0:T].cpu().numpy().tolist() if vol is not None else None})
        out["shares"].append(np.mean(shares, 0))
    pe = np.concatenate(out["price_err"])
    pt = np.concatenate(out["price_true"])
    pe_one_step = np.concatenate(out["price_err_1step"])
    res = {
        "price_MAE": float(pe.mean()),
        "price_MAE_pct": float(100 * (pe / pt).mean()),
        "price_MAE_h1": float(np.mean(out["price_err_h"][1])),
        "price_MAE_1step": float(pe_one_step.mean()),
        "price_MAE_1step_pct": float(100 * (pe_one_step / pt).mean()),
        "price_MAE_by_h": {h: float(np.mean(v)) for h, v in out["price_err_h"].items()},
        "action_shares": np.mean(out["shares"], 0).mean(0).tolist(),   # [class, action] over split days
    }
    if out["vol_err"]:
        ve, vt = np.concatenate(out["vol_err"]), np.concatenate(out["vol_true"])
        res.update({"volume_MAE": float(ve.mean()), "volume_MAE_pct": float(100 * ve.sum() / vt.sum())})
    return res, out["paths"]


def baselines(trajs, split):
    """Persistence (last observed close for the whole split) and EWMA fundamental forecasts,
    with the same restarted (all h) and one-step-ahead definitions."""
    res = {}
    for name in ("Persistence", "EWMA"):
        err, err1, rel, rel1, eh = [], [], [], [], {}
        for traj in trajs:
            t0, T = _split_bounds(traj, split)
            lp = traj["log_price"].exp().cpu().numpy()
            lf = traj["log_fundamental"].exp().cpu().numpy()
            prev = np.concatenate([[100.0], lp])  # prev[t] = close entering step t
            true = lp[t0:T]
            if name == "Persistence":
                pred, pred1 = np.full(T - t0, prev[t0]), prev[t0:T]
            else:
                pred, pred1 = np.full(T - t0, lf[t0]), lf[t0:T]
            e = np.abs(pred - true)
            e1 = np.abs(pred1 - true)
            err.append(e)
            rel.append(e / true)
            err1.append(e1)
            rel1.append(e1 / true)
            for h in range(len(e)):
                eh.setdefault(h + 1, []).append(e[h])
        res[name] = {"price_MAE": float(np.concatenate(err).mean()),
                     "price_MAE_pct": float(100 * np.concatenate(rel).mean()),
                     "price_MAE_h1": float(np.mean(eh[1])),
                     "price_MAE_1step": float(np.concatenate(err1).mean()),
                     "price_MAE_1step_pct": float(100 * np.concatenate(rel1).mean()),
                     "price_MAE_by_h": {h: float(np.mean(v)) for h, v in eh.items()}}
    return res


def run_job(job):
    ticker, seed, model_name, opts = job
    out_dir = os.path.join(opts["out_root"], ticker, "jobs")
    out_path = os.path.join(out_dir, f"seed{seed}_{model_name.lower()}.json")
    checkpoint_path = out_path[:-len(".json")] + "_rule_model.pt"
    if os.path.isfile(out_path) and os.path.isfile(checkpoint_path):
        with open(out_path) as f:
            try:
                cached_result = json.load(f)
            except json.JSONDecodeError:
                cached_result = {}
        if cached_result.get("status") == "ok" and cached_result.get("run_config") == opts["run_config"]:
            return out_path, "cached"
    torch.set_num_threads(1)
    device = torch.device("cpu")
    base = os.path.join(opts["pretrained_root"], f"market_{seed}")
    t_start = time.time()
    try:
        args = args_from_parameters_csv(os.path.join(base, "metrics", "parameters.csv"))
        set_chartist_features(getattr(args, "chartist_features", "all"))
        args.sim_integer_shares = True
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        closes, volumes, slow_misp = load_stock(opts["data_dir"], ticker, opts["n_episodes"], opts["slow_span"])
        if not opts["no_volume"] and (volumes is None or volumes.isna().any()):
            raise ValueError(f"{ticker}: missing volume data in {opts['data_dir']}/volumes.csv")
        if opts["fundamental"] == "pe":
            rel = read_stock_table(opts["pe_csv"])
            if ticker not in rel.columns:
                raise ValueError(f"{ticker}: no earnings data in {opts['pe_csv']}")
            slow_misp = rel[ticker].reindex(closes.index)
            if slow_misp.isna().any():
                raise ValueError(f"{ticker}: {int(slow_misp.isna().sum())} days without TTM EPS")
        abm_vol = abm2_volume_median(base, args.drop_initial_steps)
        trajs, scale, vol_ref = build_episodes(closes, volumes, args, opts["band"], opts["ewma_span"], abm_vol,
                                               device, use_volume=not opts["no_volume"],
                                               fundamental_mode=opts["fundamental"], slow_misp=slow_misp,
                                               abm_misp_std=opts["abm_misp_std"])
        model = MarketMLPEnsemble(input_dim=len(FEATURE_COLUMNS), hidden_dim=args.hidden_dim).to(device)
        model.load_state_dict(torch.load(os.path.join(base, "models", "market_rule_model.pt"), map_location=device))
        cfg = MarketPiecewiseConfig(**build_weighted_market_config(args))
        sim = build_sim(args, model.state_dict(), model_name, cfg, device)
        use_vol = "volume" in trajs[0]
        loss_kw = dict(lambda_price=args.lambda_price, lambda_activity=args.lambda_activity,
                       lambda_volume=args.lambda_volume if use_vol else 0.0)
        result = {"ticker": ticker, "seed": seed, "model": model_name, "price_scale": scale,
                  "fundamental": opts["fundamental"], "slow_span": opts["slow_span"],
                  "volume_ref_shares": vol_ref, "abm_volume_median": abm_vol, "uses_volume": use_vol,
                  "n_episodes": len(trajs), "split": [trajs[0]["drop_initial_steps"], trajs[0]["train_end"],
                                                      trajs[0]["val_end"], EP_LEN],
                  "dates": [trajs[0]["date"][0], trajs[-1]["date"][-1]]}
        if model_name != "Pretrained":
            lr = args.diff_lr if model_name == "Finetuned" else opts["macroonly_lr"]
            sim, hist, best = train_filtered(trajs, sim, cfg, opts["epochs"] or args.diff_epochs, lr,
                                             getattr(args, "diff_rollout_curriculum", None), loss_kw)
            result.update({"lr": lr, "best_val_loss": best, "history": hist})
        recs = filter_agent_states(trajs, sim, cfg)
        torch.manual_seed(seed)
        for split in ("val", "test"):
            ev, paths = restarted_eval(trajs, sim, cfg, split, opts["n_samples"])
            result[split] = ev
            if split == "test":
                result["test_paths"] = paths
        # trader behaviour along the true price path (filtered), all 50 days of every episode
        result["traders"] = {
            "probs": np.stack([r["probs"] for r in recs]).tolist(),            # [ep, t, class, action]
            "trend": np.stack([r["trend"] for r in recs]).tolist(),
            "log_mispricing": np.stack([r["log_mispricing"] for r in recs]).tolist(),
            "class_inventory": np.stack([r["class_inventory"] for r in recs]).tolist(),
        }
        if model_name == "Pretrained" and seed == opts["seeds"][0]:
            result["baselines"] = {s: baselines(trajs, s) for s in ("val", "test")}
            result["series"] = [{"date": t["date"], "price": t["log_price"].exp().tolist(),
                                 "fundamental": t["log_fundamental"].exp().tolist(),
                                 "volume": t["volume"].tolist() if "volume" in t else None} for t in trajs]
        os.makedirs(out_dir, exist_ok=True)
        torch.save(sim.rule_ensemble.state_dict(), checkpoint_path)
        result["status"] = "ok"
    except Exception:
        result = {"ticker": ticker, "seed": seed, "model": model_name, "status": "error",
                  "error": traceback.format_exc()}
    result["run_config"] = opts["run_config"]
    result["elapsed_s"] = time.time() - t_start
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, default=float)
    return out_path, result["status"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(DATA_DIR / "yahoo_sp500_2021"),
                    help="Directory for closes.csv and volumes.csv. Missing inputs are downloaded from Yahoo Finance.")
    ap.add_argument("--pretrained_root", default="results_experiment")
    ap.add_argument("--tickers", nargs="+", default=PAPER_TICKERS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(15)))
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--n_episodes", type=int, default=25)
    ap.add_argument("--band", nargs=2, type=float, default=[75.0, 128.0],
                    help="Reachable price band of the simulator; returns are shrunk to fit it")
    ap.add_argument("--ewma_span", type=float, default=20.0)
    ap.add_argument("--fundamental", choices=["ewma", "slow", "slow_z", "pe", "none"], default="pe",
                    help="Fundamental proxy (default: relative earnings yield from SEC filings).")
    ap.add_argument("--slow_span", type=float, default=200.0, help="Span (days) of the slow EWMA")
    ap.add_argument("--pe_csv", default=str(DATA_DIR / "pe_fundamental/relative_ey.csv"),
                    help="Relative earnings yield CSV. Generated from SEC EDGAR when missing (requires SEC_USER_AGENT).")
    ap.add_argument("--abm_misp_std", type=float, default=PAPER_ABM_MISP_STD,
                    help="Target log-mispricing standard deviation for pe and slow_z")
    ap.add_argument("--macroonly_lr", type=float, default=PAPER_MACROONLY_LR,
                    help="Macro-only learning rate for the real-stock experiments (default: 0.003)")
    ap.add_argument("--epochs", type=int, default=0, help="0 = diff_epochs of the pretrained config (40)")
    ap.add_argument("--n_samples", type=int, default=5)
    ap.add_argument("--no_volume", action="store_true")
    ap.add_argument("--out_root", default="real_stock_episodes")
    ap.add_argument("--workers", type=int, default=100)
    a = ap.parse_args()
    if min(a.n_episodes, a.n_samples, a.workers) < 1:
        ap.error("--n_episodes, --n_samples and --workers must be positive")
    if a.epochs < 0:
        ap.error("--epochs must be non-negative")
    if not math.isfinite(a.macroonly_lr) or a.macroonly_lr <= 0:
        ap.error("--macroonly_lr must be positive and finite")
    tickers = list(dict.fromkeys(a.tickers))
    seeds = list(dict.fromkeys(a.seeds))
    models = list(dict.fromkeys(a.models))
    opts = {k: getattr(a, k) for k in ("data_dir", "pretrained_root", "n_episodes", "band", "ewma_span", "fundamental", "slow_span", "abm_misp_std", "pe_csv",
                                       "macroonly_lr", "epochs", "n_samples", "no_volume", "out_root", "seeds")}
    try:
        data_digests = prepare_stock_data(a.data_dir, a.pe_csv, tickers, a.n_episodes,
                                         use_volume=not a.no_volume, use_pe=a.fundamental == "pe")
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        raise SystemExit(f"Could not prepare S&P 500 inputs: {exc}") from exc
    config = {k: v for k, v in opts.items() if k != "out_root"}
    opts["run_config"] = hashlib.sha256(json.dumps([config, data_digests], sort_keys=True).encode()).hexdigest()
    jobs = [(ticker, seed, model, opts) for ticker in tickers for seed in seeds for model in models]
    jobs.sort(key=lambda job: job[2] == "Pretrained")
    workers = min(a.workers, len(jobs))
    print(f"{len(jobs)} jobs ({len(tickers)} stocks x {len(seeds)} seeds x {len(models)} models) "
          f"on {workers} workers", flush=True)
    failed = 0
    with get_context("spawn").Pool(workers) as pool:
        for i, (path, status) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {status:6s} {path}", flush=True)
            failed += status == "error"
    if failed:
        raise SystemExit(f"{failed} S&P 500 job(s) failed. See the JSON files above for details.")


if __name__ == "__main__":
    main()
