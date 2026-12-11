import argparse
import concurrent.futures
import csv
import functools
import multiprocessing

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ABMs.Chiarella.ChiarellaMarketModel import ChiarellaMarketABM, MarketConfig
from Chiarella.models import MarketMLPEnsemble
from Chiarella.utilities.data_reader import FEATURE_COLUMNS, load_market_runs, split_by_time


def get_device():
    if torch.cuda.is_available():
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


def get_market_args(argv=None, *, paper_defaults=True):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", default="results/market")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_run", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=32,
                        help="Hidden layer width for each per-class MLP agent policy")
    parser.add_argument("--fund_fixed", action="store_true",
                        help="Macro stage only: replace the fundamentalist with a frozen, "
                             "feature-blind NoisePolicy, so only the chartist is a learned rule.")
    parser.add_argument("--freeze_fund_noise", action="store_true",
                        help="Macro stage only: freeze the fundamentalist (at its "
                             "micro-trained weights) and the noise policy, so macro "
                             "training only updates the chartist.")
    parser.add_argument("--time_steps", type=int, default=200)
    parser.add_argument("--n_traders", type=int, default=9)
    parser.add_argument("--n_fundamentalists", type=int, default=3)
    parser.add_argument("--n_chartists", type=int, default=3)
    parser.add_argument("--n_noise", type=int, default=3)
    parser.add_argument("--initial_price", type=float, default=100.0)
    parser.add_argument("--initial_fundamental", type=float, default=100.0)
    parser.add_argument("--fund_initial_cash", type=float, default=10000.0)
    parser.add_argument("--chart_initial_cash", type=float, default=10000.0)
    parser.add_argument("--noise_initial_cash", type=float, default=10000.0)
    parser.add_argument("--initial_inventory", type=int, default=10)
    parser.add_argument("--fund_trade_size", type=int, default=1)
    parser.add_argument("--chart_trade_size", type=int, default=1)
    parser.add_argument("--noise_trade_size", type=int, default=1)
    parser.add_argument("--max_inventory", type=int, default=20)
    parser.add_argument("--impact_strength", type=float, default=0.01)
    parser.add_argument("--trend_window", type=int, default=5)
    parser.add_argument("--vol_window", type=int, default=10)
    parser.add_argument("--fundamental_reversion", type=float, default=0.03)
    parser.add_argument("--fundamental_vol", type=float, default=0.01)
    parser.add_argument("--fundamental_anchor", type=float, default=100.0)
    parser.add_argument("--fund_score_coef", type=float, default=5.0)
    parser.add_argument("--fund_buy_threshold_ABM1", type=float, default=0.08)
    parser.add_argument("--fund_sell_threshold_ABM1", type=float, default=-0.08)
    parser.add_argument("--chart_score_coef", type=float, default=50.0)
    parser.add_argument("--chart_buy_threshold_ABM1", type=float, default=0.08)
    parser.add_argument("--chart_sell_threshold_ABM1", type=float, default=-0.08)
    parser.add_argument("--trend_demand_beta", type=float, default=30.0)
    parser.add_argument("--trend_demand_theta", type=float, default=0.005)
    parser.add_argument("--chart_buy_threshold_ABM2", type=float, default=0.08)
    parser.add_argument("--chart_sell_threshold_ABM2", type=float, default=-0.08)
    parser.add_argument("--fund_buy_threshold_ABM2", type=float, default=0.08)
    parser.add_argument("--fund_sell_threshold_ABM2", type=float, default=-0.08)
    parser.add_argument("--noise_buy_prob", type=float, default=1 / 3)
    parser.add_argument("--noise_sell_prob", type=float, default=1 / 3)
    parser.add_argument("--score_noise_std", type=float, default=0.05)
    parser.add_argument("--opposite_chartist_rule", action="store_true",
                        help="Use ABM2 chartist rule 2: the ABM1 chartist rule with the sign "
                             "inverted (score = -chart_score_coef * trend, ABM1 thresholds).")
    parser.add_argument("--negate_trend_demand_rule", action="store_true",
                        help="Flip the sign of ABM2 chartist rule 1 (quadratic contrarian rule). "
                             "Mutually exclusive with --opposite_chartist_rule.")
    parser.add_argument("--trend_takeprofit_mstar", type=float, default=0.0,
                        help="If > 0, ABM2 chartist rule 1 becomes the take-profit rule "
                             "score = trend_demand_beta * m * (1 - (m / mstar)^2): trend-following "
                             "for |m| < mstar, contrarian beyond (theta is unused).")
    parser.add_argument("--abm_sim", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--calibrate_abm1", action=argparse.BooleanOptionalAction, default=False,
                        help="Fit and evaluate the classical ABM1 baseline using the ABM2 macro data.")
    parser.add_argument("--abm_workers", type=int, default=50)
    parser.add_argument("--standard_data_dir", default=None,
                        help="Directory for standard (micro) ABM CSVs (default: <base_dir>/output/data_standard)")
    parser.add_argument("--weighted_data_dir", default=None,
                        help="Directory for weighted/piecewise (macro target) ABM CSVs (default: <base_dir>/output/data_weighted)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr_schedule", default="cosine", choices=["none", "cosine"],
                        help="Micro training LR schedule: cosine decays --lr to --lr * --lr_min_factor over --epochs")
    parser.add_argument("--lr_min_factor", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lambda_score", type=float, default=1.0,
                        help="Positive values enable fundamentalist score regression and the rule-margin loss.")
    parser.add_argument("--lambda_order", type=float, default=0.5,
                        help="Enables the signed-order loss when > 0; also its weight for noise traders")
    parser.add_argument("--lambda_score_fund", type=float, default=3.0,
                        help="Extra score-regression weight for fundamentalists")
    parser.add_argument("--lambda_order_fund", type=float, default=1.5,
                        help="Extra signed-order loss weight for fundamentalists")
    parser.add_argument("--fund_action_reweight", type=float, default=0.75,
                        help="Inverse-frequency action reweighting strength for fundamentalists (0-1)")
    parser.add_argument("--lambda_order_chart", type=float, default=1.0,
                        help="Extra signed-order loss weight for chartists")
    parser.add_argument("--chart_action_reweight", type=float, default=0.5,
                        help="Inverse-frequency action reweighting strength for chartists (0-1)")
    parser.add_argument("--lambda_rule", type=float, default=1.0,
                        help="Weight for per-agent score-vs-threshold rule loss")
    parser.add_argument("--rule_margin", type=float, default=0.01,
                        help="Margin used by the per-agent rule loss around buy/sell thresholds")
    parser.add_argument("--chartist_features", choices=["all", "stationary", "trend"], default="all",
                        help="Inputs of the neural chartist rule: every feature, only stationary "
                             "ones, or only the trend.")
    parser.add_argument("--diff_epochs", type=int, default=50)
    parser.add_argument("--diff_lr", type=float, default=3e-4,
                        help="LR for Finetuned diff-sim (micro-pretrained f/c heads → macro finetune)")
    parser.add_argument("--macroonly_lr", type=float, default=1e-4,
                        help="LR for MacroOnly diff-sim (random f/c heads trained from macro loss alone)")
    parser.add_argument("--diff_rollout_curriculum", type=int, nargs="*", default=None,
                        help="Window lengths of a macro-training curriculum, e.g. 1 5: the epochs "
                             "are split into equal stages; overrides --diff_rollout_steps. "
                             "Pass no values to use --diff_rollout_steps for the whole run.")
    parser.add_argument("--lambda_volume", type=float, default=0.0,
                        help="Weight of the log(1 + traded volume) MSE in the macro loss (0 = price only).")
    parser.add_argument("--lambda_macro", type=float, default=0.0,
                        help="Weight of the macro panel series (return, volatility, mispricing, aggregate demand, "
                             "per-class demand / inventory / wealth) in the macro loss, each as a squared error "
                             "z-scored by its std over the train range (0 = off).")
    parser.add_argument("--sim_integer_shares", action=argparse.BooleanOptionalAction, default=False,
                        help="Differentiable simulator caps buys by floor(cash / price), as the ABM trades whole shares.")
    parser.add_argument("--finetune_logit_scale", type=float, default=1.0,
                        help="Multiply the output layer of the warm-started chartist MLP by this factor "
                             "before macro finetuning (< 1 desaturates the softmax so the tails get gradient).")
    parser.add_argument("--diff_rollout_steps", type=int, default=5,
                        help="Truncated-BPTT chunk length for the autonomous macro rollout")
    parser.add_argument("--macro_reseed_from_truth", action=argparse.BooleanOptionalAction, default=False,
                        help="Macro stage only: start every training/validation rollout window "
                             "from the true ABM state instead of chaining the model's own "
                             "predicted state across windows.")
    parser.add_argument("--lambda_price", type=float, default=1.0)
    parser.add_argument("--lambda_activity", type=float, default=0.05,
                        help="Weight for the zero-target activity regularizer (prevents collapsing to all-hold)")
    parser.add_argument("--train_frac", type=float, default=0.7)
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15,
                        help="Expected test fraction; must equal 1 minus the train and validation fractions.")
    parser.add_argument("--drop_initial_steps", type=int, default=5)
    if paper_defaults:
        parser.set_defaults(
            base_dir=None,
            abm_sim=True,
            abm_workers=4,
            calibrate_abm1=True,
            n_run=20,
            time_steps=50,
            n_traders=2500,
            n_fundamentalists=1000,
            n_chartists=1000,
            n_noise=500,
            fund_initial_cash=1000.0,
            chart_initial_cash=1000.0,
            noise_initial_cash=1000.0,
            fund_trade_size=3,
            chart_trade_size=3,
            max_inventory=100,
            impact_strength=0.03,
            fund_buy_threshold_ABM2=0.20,
            fund_sell_threshold_ABM2=-0.20,
            chart_buy_threshold_ABM1=0.0,
            chart_sell_threshold_ABM1=-0.171,
            chart_buy_threshold_ABM2=0.1,
            chart_sell_threshold_ABM2=-0.1,
            trend_takeprofit_mstar=0.012,
            trend_demand_beta=60.0,
            noise_buy_prob=0.33,
            noise_sell_prob=0.33,
            chartist_features="trend",
            hidden_dim=64,
            train_frac=0.69,
            val_frac=0.16,
            lr=0.003,
            epochs=20,
            batch_size=1024,
            diff_epochs=40,
            diff_lr=0.001,
            macroonly_lr=0.001,
            macro_reseed_from_truth=True,
            diff_rollout_curriculum=[1, 5],
            lambda_volume=0.003,
            sim_integer_shares=True,
            finetune_logit_scale=0.1,
        )
    args = parser.parse_args(argv)
    if args.base_dir is None:
        args.base_dir = f"results_experiment/market_{args.seed}"
    if args.opposite_chartist_rule and args.negate_trend_demand_rule:
        parser.error("--opposite_chartist_rule and --negate_trend_demand_rule are "
                     "mutually exclusive (they select different chartist rules).")
    return args


def args_from_parameters_csv(path: str):
    """Load saved run settings, retaining historical defaults for omitted values."""
    retired_parameters = {"trend_demand_gamma", "lambda_score_chart"}
    argv = []
    with open(path) as f:
        for row in csv.DictReader(f):
            key, value = row["parameter"], row["value"]
            if key in retired_parameters or value in ("", "None", "False"):
                continue
            if value == "True":
                argv += [f"--{key}"]
            elif value.startswith("[") and value.endswith("]"):  # nargs="+" options saved as a list
                argv += [f"--{key}", *value.strip("[]").replace(",", " ").split()]
            else:
                argv += [f"--{key}", value]
    return get_market_args(argv, paper_defaults=False)


def _base_market_config(args, run_seed: int | None = None) -> dict:
    return {
        "n_traders": args.n_traders,
        "n_fundamentalists": args.n_fundamentalists,
        "n_chartists": args.n_chartists,
        "n_noise": args.n_noise,
        "time_steps": args.time_steps,
        "seed": args.seed if run_seed is None else run_seed,
        "initial_price": args.initial_price,
        "initial_fundamental": args.initial_fundamental,
        "fund_initial_cash": args.fund_initial_cash,
        "chart_initial_cash": args.chart_initial_cash,
        "noise_initial_cash": args.noise_initial_cash,
        "initial_inventory": args.initial_inventory,
        "fund_trade_size": args.fund_trade_size,
        "chart_trade_size": args.chart_trade_size,
        "noise_trade_size": args.noise_trade_size,
        "max_inventory": args.max_inventory,
        "impact_strength": args.impact_strength,
        "trend_window": args.trend_window,
        "vol_window": args.vol_window,
        "fundamental_reversion": args.fundamental_reversion,
        "fundamental_vol": args.fundamental_vol,
        "fundamental_anchor": args.fundamental_anchor,
        "fund_score_coef": args.fund_score_coef,
        "fund_buy_threshold": args.fund_buy_threshold_ABM1,
        "fund_sell_threshold": args.fund_sell_threshold_ABM1,
        "noise_buy_prob": args.noise_buy_prob,
        "noise_sell_prob": args.noise_sell_prob,
        "score_noise_std": args.score_noise_std,
    }


def build_standard_market_config(args, run_seed: int | None = None) -> dict:
    """Config for the standard ABM (ABM1), used for micro training."""
    config = _base_market_config(args, run_seed=run_seed)
    config.update(
        {
            "chart_score_coef": args.chart_score_coef,
            "chart_buy_threshold": args.chart_buy_threshold_ABM1,
            "chart_sell_threshold": args.chart_sell_threshold_ABM1,
        }
    )
    return config


def build_weighted_market_config(args, run_seed: int | None = None) -> dict:
    """Config for the macro-target ABM (ABM2)."""
    config = _base_market_config(args, run_seed=run_seed)
    config.update(
        {
            "fund_buy_threshold": args.fund_buy_threshold_ABM2,
            "fund_sell_threshold": args.fund_sell_threshold_ABM2,
            "chart_score_coef": args.chart_score_coef,
            "chart_buy_threshold": args.chart_buy_threshold_ABM1,
            "chart_sell_threshold": args.chart_sell_threshold_ABM1,
            "trend_demand_beta": args.trend_demand_beta,
            "trend_demand_theta": args.trend_demand_theta,
            "trend_buy_threshold": args.chart_buy_threshold_ABM2,
            "trend_sell_threshold": args.chart_sell_threshold_ABM2,
            "chartist_negate": not args.opposite_chartist_rule,
            "trend_demand_negate": args.negate_trend_demand_rule,
            "trend_takeprofit_mstar": args.trend_takeprofit_mstar,
        }
    )
    return config


def _true_params(args, fund_buy: float, fund_sell: float, chartist: dict) -> dict:
    return {
        "fundamentalist": {"alpha": args.fund_score_coef, "theta_buy": fund_buy, "theta_sell": fund_sell},
        "chartist": chartist,
        "noise": {"p_buy": args.noise_buy_prob, "p_sell": args.noise_sell_prob},
    }


def build_market_true_params(args) -> dict:
    """Ground-truth rule parameters of the standard ABM (ABM1)."""
    linear_chartist = {
        "alpha": args.chart_score_coef,
        "theta_buy": args.chart_buy_threshold_ABM1,
        "theta_sell": args.chart_sell_threshold_ABM1,
    }
    return _true_params(args, args.fund_buy_threshold_ABM1, args.fund_sell_threshold_ABM1, linear_chartist)


def build_weighted_true_params(args) -> dict:
    """Ground-truth rule parameters of the macro-target ABM (ABM2)."""
    if args.opposite_chartist_rule:
        chartist = build_market_true_params(args)["chartist"]
    else:
        chartist = {
            "beta": -args.trend_demand_beta if args.negate_trend_demand_rule else args.trend_demand_beta,
            "theta": args.trend_demand_theta,
            "mstar": args.trend_takeprofit_mstar,
            "theta_buy": args.chart_buy_threshold_ABM2,
            "theta_sell": args.chart_sell_threshold_ABM2,
        }
    return _true_params(args, args.fund_buy_threshold_ABM2, args.fund_sell_threshold_ABM2, chartist)


def load_split(data_dir: str, args):
    """Load all runs in data_dir and split them in time into train/val/test."""
    micro_df, macro_df = load_market_runs(data_dir)
    bundle = split_by_time(
        micro_df,
        macro_df,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        drop_initial_steps=args.drop_initial_steps,
    )
    return micro_df, macro_df, bundle


def _run_one_simulation(simulate, build_config, args, out_dir: str, save_plots: bool, run_seed: int) -> None:
    simulate(build_config(args, run_seed=run_seed), out_dir, save_plots=save_plots)


def run_simulations(simulate, build_config, args, out_dir: str, label: str) -> None:
    """Run args.n_run ABM simulations (seeds args.seed * n_run + run), in parallel if abm_workers > 1.

    Parallel runs use processes, not threads: the ABM step and the CSV writing are
    pure Python and would be serialized by the GIL."""
    n_workers = max(1, min(int(args.abm_workers), args.n_run))
    seeds = [args.seed * args.n_run + run for run in range(args.n_run)]
    run_one = functools.partial(
        _run_one_simulation, simulate, build_config, args, out_dir, n_workers <= 1
    )

    if n_workers == 1:
        for run_seed in tqdm(seeds, desc=f"Running {label} market simulations"):
            run_one(run_seed)
        return
    # spawn: the parent may already hold CUDA / OpenMP state that must not be forked.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(run_one, run_seed) for run_seed in seeds]
        for fut in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc=f"Running {label} market simulations ({n_workers} processes)",
        ):
            fut.result()


def learned_rule_rollout_from_reference(
    args,
    model: MarketMLPEnsemble,
    device,
    full_macro: pd.DataFrame,
    ref_micro: pd.DataFrame,
    ref_macro: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Roll out the learned rule on a held-out time segment using the observed
    initial market state and exogenous fundamental path from that segment.

    The market mechanics are identical to the ABM. Only the agent decision
    rule is replaced by the learned MLP-based rule ensemble.
    """
    if len(ref_micro) == 0 or len(ref_macro) == 0:
        return ref_micro.iloc[0:0].copy(), ref_macro.iloc[0:0].copy()

    ref_macro = ref_macro.sort_values("time").reset_index(drop=True)
    start_time = int(ref_macro["time"].iloc[0])
    run_seed = int(ref_macro["run"].iloc[0])
    abm = ChiarellaMarketABM(MarketConfig(**build_standard_market_config(args, run_seed=run_seed)))

    init_rows = (
        ref_micro[ref_micro["time"] == start_time]
        .sort_values("trader_id")
        .reset_index(drop=True)
    )
    full_run_macro = (
        full_macro[full_macro["run"] == run_seed]
        .sort_values("time")
        .reset_index(drop=True)
    )
    hist_macro = full_run_macro[full_run_macro["time"] < start_time].copy()

    if len(init_rows):
        abm.trader_class = init_rows["trader_class"].astype(str).to_numpy()
        abm.trader_id = init_rows["trader_id"].to_numpy(dtype=np.int64)
        abm.inventory = init_rows["inventory"].to_numpy(dtype=np.int64)
        abm.cash = init_rows["cash"].to_numpy(dtype=np.float64)
        abm.prev_action = init_rows["prev_action"].to_numpy(dtype=np.int64)
        abm.price = float(init_rows["price"].iloc[0])
        abm.prev_price = float(init_rows["prev_price"].iloc[0])
        abm.fundamental = float(init_rows["fundamental"].iloc[0])
        abm._last_agg_demand = float(init_rows["prev_agg_demand"].iloc[0])

    if len(hist_macro):
        abm.price_history = hist_macro["price"].astype(float).tolist()
        abm.return_history = [0.0] + hist_macro["return"].astype(float).tolist()
        abm.fundamental_history = hist_macro["fundamental"].astype(float).tolist()
    else:
        abm.price_history = [abm.price]
        abm.return_history = [0.0]
        abm.fundamental_history = [abm.fundamental]

    micro_frames: list[pd.DataFrame] = []
    macro_rows: list[dict] = []

    for _, macro_row in ref_macro.iterrows():
        t = int(macro_row["time"])
        abm.fundamental = float(macro_row["fundamental"])
        global_state = abm._global_features(t)
        features_df = abm._build_trader_features(global_state)

        x = torch.tensor(
            features_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32), device=device
        )
        class_ids = torch.tensor(
            features_df["class_id"].to_numpy(dtype=np.int64), device=device
        )

        with torch.no_grad():
            probs = model.forward_probs(x, class_ids).cpu().numpy()

        probs = np.clip(probs, 1e-8, None)
        probs = probs / probs.sum(axis=1, keepdims=True)
        actions = np.array(
            [int(abm.rng.choice(3, p=probs[idx])) for idx in range(probs.shape[0])],
            dtype=np.int64,
        )

        micro_step, summary = abm.execute_orders(t, global_state, features_df, actions)
        micro_frames.append(micro_step.assign(run=run_seed))
        macro_rows.append({"run": run_seed, **summary})

    return pd.concat(micro_frames, ignore_index=True), pd.DataFrame(macro_rows)
