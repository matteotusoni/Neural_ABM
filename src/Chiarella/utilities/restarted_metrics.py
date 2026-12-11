"""Macro errors for rollouts initialized at the start of the test segment."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ABMs.Chiarella.ChiarellaMarketModelPiecewise import MarketPiecewiseConfig
from Chiarella.models.mlp import set_chartist_features
from Chiarella.models.diff_sim import make_diff_sim_from_config
from Chiarella.utilities.data_reader import FEATURE_COLUMNS
from Chiarella.utilities.utilities import (
    args_from_parameters_csv,
    load_split,
    build_weighted_market_config,
)
from Chiarella.utilities.train_diff import build_trajectories_from_micro_macro, _true_state_at, _split_bounds

dev = torch.device("cpu")
# relative MAE: sum |model - ABM2| / sum |ABM2| * 100, over all test steps of the restarted rollouts
PCT_COLUMNS = ["price", "return", "volatility", "mispricing", "aggregate_signed_demand", "total_volume"]
iT, iM = FEATURE_COLUMNS.index("trend"), FEATURE_COLUMNS.index("log_mispricing")


def new_sim(a, cfg):
    return make_diff_sim_from_config(cfg, dev, hidden_dim=a.hidden_dim, fund_fixed=a.fund_fixed,
                                     freeze_non_chartist=a.freeze_fund_noise, integer_shares=True)


def rule_sim(a, cfg, chart_score, cb, cs, fund_b, fund_s):
    """Simulator whose chartist / fundamentalist are probit threshold rules on the raw features."""
    sim = new_sim(a, cfg).eval()
    normal = torch.distributions.Normal(0.0, a.score_noise_std)

    def pl(score, b, s):
        pb = 1 - normal.cdf(b - score)
        ps = normal.cdf(s - score)
        return torch.log(torch.stack([ps, (1 - pb - ps).clamp(min=1e-9), pb], -1).clamp(min=1e-9))
    ch = lambda x: pl(chart_score(x[:, iT]), cb, cs)
    fu = lambda x: pl(a.fund_score_coef * x[:, iM], fund_b, fund_s)
    ens = sim.rule_ensemble
    for mod, f in ((ens.chartist_mlp, ch), (ens.fundamentalist_mlp, fu)):
        mod.forward_logits = f
        mod.forward_probs = lambda x, f=f: f(x).exp()
    with torch.no_grad():
        ens.noise_mlp.logits.copy_(torch.tensor([a.noise_sell_prob, 1 - a.noise_buy_prob - a.noise_sell_prob, a.noise_buy_prob]).log())
    return sim, True


def compute_restarted_metrics(run_dirs):
    rows = []
    for base in run_dirs:
        a = args_from_parameters_csv(f"{base}/metrics/parameters.csv")
        set_chartist_features("all")
        micro, macro, bundle = load_split(a.weighted_data_dir or f"{base}/output/data_weighted", a)
        trajs = build_trajectories_from_micro_macro(micro, macro, dev, drop_initial_steps=a.drop_initial_steps, train_frac=a.train_frac, val_frac=a.val_frac)
        test = bundle.test_micro[bundle.test_micro.class_id.isin([0, 1])].reset_index(drop=True)
        cfg = MarketPiecewiseConfig(**build_weighted_market_config(a))
        models = {}
        set_chartist_features(a.chartist_features)
        s = new_sim(a, cfg)
        checkpoint = torch.load(f"{base}/models/market_rule_model.pt", map_location=dev)
        s.rule_ensemble.load_state_dict(checkpoint, strict=False)
        models["Pretrained"] = (s.eval(), False)
        for name, f in (("Finetuned", "finetuned"), ("MacroOnly", "macroonly")):
            s = new_sim(a, cfg)
            checkpoint = torch.load(f"{base}/models/{f}_diff_market_sim.pt", map_location=dev)
            s.load_state_dict(checkpoint)
            models[name] = (s.eval(), False)
        calibration = Path(base) / "calibration_indep/calibration_result.json"
        if calibration.is_file():
            with calibration.open() as handle:
                best = json.load(handle)["best_params"]
            models["ABM1 calibrated"] = rule_sim(a, cfg, lambda t: best["chart_score_coef"] * t, best["chart_buy_threshold"], best["chart_sell_threshold"],
                                                 best["fund_buy_threshold"], best["fund_sell_threshold"])
        if a.trend_takeprofit_mstar > 0 and not (a.opposite_chartist_rule or a.negate_trend_demand_rule):
            models["ABM2 rules (floor)"] = rule_sim(a, cfg, lambda t: a.trend_demand_beta * t * (1 - (t / a.trend_takeprofit_mstar) ** 2),
                                                    a.chart_buy_threshold_ABM2, a.chart_sell_threshold_ABM2, a.fund_buy_threshold_ABM2, a.fund_sell_threshold_ABM2)
        for name, (s, raw) in models.items():
            set_chartist_features("all" if raw else a.chartist_features)
            torch.manual_seed(0)
            pe, p1, ve, pr_, p1r, vg = [], [], [], [], [], []
            err = {c: [] for c in PCT_COLUMNS}
            ref = {c: [] for c in PCT_COLUMNS}
            err_h1, ref_h1 = [], []
            for tr in trajs:
                t0, T = _split_bounds(tr, "test")
                g = macro[macro.run == int(tr["run"])].set_index("time")
                g_ret = np.log(g["price"] / g["price"].shift(1).fillna(cfg.initial_price)).to_numpy()
                for _ in range(5):
                    with torch.no_grad():
                        st, aux = s.simulate(_true_state_at(tr, t0, s, cfg), T - t0, log_fundamentals=tr["log_fundamental"][t0:T], hard=True)
                    sim_price = np.array([float(x.log_price.exp()) for x in st[1:]])
                    sim_ret = np.array([float(y["ret"]) for y in aux])
                    ret_path = np.concatenate([g_ret[:t0], sim_ret])
                    sim = {
                        "price": sim_price,
                        "return": sim_ret,
                        # ABM volatility at row t is the std of the vol_window returns before t
                        "volatility": np.array([ret_path[max(t - a.vol_window, 0):t].std() for t in range(t0, T)]),
                        "mispricing": g.loc[t0:T - 1, "fundamental"].to_numpy() - sim_price,
                        "aggregate_signed_demand": np.array([float(y["agg_demand"]) for y in aux]),
                        "total_volume": np.array([float(y["total_volume"]) for y in aux]),
                    }
                    for c in PCT_COLUMNS:
                        true = g.loc[t0:T - 1, c].to_numpy(dtype=float)
                        err[c].append(np.abs(sim[c] - true))
                        ref[c].append(np.abs(true))
                    err_h1.append(abs(sim_price[0] - g.loc[t0, "price"]))
                    ref_h1.append(g.loc[t0, "price"])
                    for i, (x, y) in enumerate(zip(st[1:], aux)):
                        gp = g.loc[t0 + i, "price"]
                        e = abs(float(x.log_price.exp()) - gp)
                        pe.append(e)
                        pr_.append(e / gp)
                        if i == 0:
                            p1.append(e)
                            p1r.append(e / gp)
                        volume = g.loc[t0 + i, "total_volume"]
                        ve.append(abs(float(y["total_volume"]) - volume))
                        vg.append(volume)
            X = torch.tensor(test[FEATURE_COLUMNS].to_numpy(np.float32))
            C = torch.tensor(test.class_id.to_numpy())
            with torch.no_grad():
                P = s.rule_ensemble.forward_probs(X, C).numpy()
            yv = test.action.to_numpy()
            row = dict(
                seed=base, model=name, price_MAE=np.mean(pe), price_MAE_h1=np.mean(p1), volume_MAE=np.mean(ve),
                price_pct=100 * np.mean(pr_), price_h1_pct=100 * np.mean(p1r),
                volume_pct=100 * np.sum(ve) / np.sum(vg),
            )
            row.update({f"{c}_mae_pct": 100 * np.concatenate(err[c]).sum() / np.concatenate(ref[c]).sum() for c in PCT_COLUMNS})
            row["price_mae_h1_pct"] = 100 * np.sum(err_h1) / np.sum(ref_h1)
            for cid, cn in ((0, "fund"), (1, "chart")):
                m = C.numpy() == cid
                pr, yy = P[m], yv[m]
                pred = pr.argmax(1)
                f1 = [2 * np.sum((pred == q) & (yy == q)) / max(np.sum(pred == q) + np.sum(yy == q), 1) for q in range(3)]
                row[f"{cn}_F1"] = np.mean(f1); row[f"{cn}_Brier"] = np.mean(np.sum((pr - np.eye(3)[yy]) ** 2, 1))
            rows.append(row)
    return pd.DataFrame(rows)
