import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ABMs.Chiarella.ChiarellaMarketModel import ACTION_NAMES
from ABMs.Chiarella.ChiarellaMarketModelPiecewise import MarketPiecewiseConfig
from Chiarella.models.diff_sim import make_diff_sim_from_config
from Chiarella.models.mlp import set_chartist_features
from Chiarella.utilities.data_reader import FEATURE_COLUMNS, MarketMicroDataset
from Chiarella.utilities.train import evaluate_rule_learner, save_json
from Chiarella.utilities.train_diff import (
    build_trajectories_from_micro_macro,
    evaluate_diff_sim,
    macro_comparison_metrics,
    _diff_sim_predictions_from_trajectories,
    _micro_comparison_from_diff_sim,
)
from Chiarella.utilities.utilities import (
    args_from_parameters_csv,
    build_weighted_market_config,
    build_weighted_true_params,
    load_split,
)

MODEL_NAME = "Calibrated"
I_TREND, I_MISPRICING = FEATURE_COLUMNS.index("trend"), FEATURE_COLUMNS.index("log_mispricing")


def calibrated_sim(a, cfg, best, device):
    """Diff simulator whose chartist / fundamentalist are the calibrated ABM1 probit threshold rules
    on the raw features, noise at the ABM's own probabilities."""
    sim = make_diff_sim_from_config(cfg, device, hidden_dim=a.hidden_dim, fund_fixed=False,
                                    freeze_non_chartist=a.freeze_fund_noise, integer_shares=a.sim_integer_shares)
    normal = torch.distributions.Normal(0.0, a.score_noise_std)

    def probit_logits(score, buy, sell):
        p_buy = 1 - normal.cdf(buy - score)
        p_sell = normal.cdf(sell - score)
        return torch.log(torch.stack([p_sell, (1 - p_buy - p_sell).clamp(min=1e-9), p_buy], -1).clamp(min=1e-9))

    rules = (
        (sim.rule_ensemble.chartist_mlp,
         lambda x: probit_logits(best["chart_score_coef"] * x[:, I_TREND],
                                 best["chart_buy_threshold"], best["chart_sell_threshold"])),
        (sim.rule_ensemble.fundamentalist_mlp,
         lambda x: probit_logits(a.fund_score_coef * x[:, I_MISPRICING],
                                 best["fund_buy_threshold"], best["fund_sell_threshold"])),
    )
    for module, logits in rules:
        module.forward_logits = logits
        module.forward_probs = lambda x, f=logits: f(x).exp()
    with torch.no_grad():
        sim.rule_ensemble.noise_mlp.logits.copy_(torch.tensor(
            [a.noise_sell_prob, 1 - a.noise_buy_prob - a.noise_sell_prob, a.noise_buy_prob]).log())
    return sim.eval()


def evaluate_seed(base, device, args=None):
    a = args if args is not None else args_from_parameters_csv(os.path.join(base, "metrics", "parameters.csv"))
    # the calibrated rules read the raw trend / mispricing columns, so every feature goes in
    set_chartist_features("all")
    weighted_dir = a.weighted_data_dir or os.path.join(base, "output", "data_weighted")
    micro, macro, bundle = load_split(weighted_dir, a)
    trajs = build_trajectories_from_micro_macro(micro, macro, device, drop_initial_steps=a.drop_initial_steps,
                                                train_frac=a.train_frac, val_frac=a.val_frac)
    cfg = MarketPiecewiseConfig(**build_weighted_market_config(a))
    with open(os.path.join(base, "calibration_indep", "calibration_result.json")) as f:
        best = json.load(f)["best_params"]
    sim = calibrated_sim(a, cfg, best, device)
    torch.manual_seed(0)

    loss_kw = dict(lambda_price=a.lambda_price, lambda_activity=a.lambda_activity,
                   lambda_volume=a.lambda_volume, lambda_macro=a.lambda_macro)
    test_eval = evaluate_diff_sim(trajs, sim, cfg, split="test", **loss_kw)
    for split in ("val", "test"):
        _diff_sim_predictions_from_trajectories(trajs, sim, cfg, split=split).to_csv(
            os.path.join(weighted_dir, f"{split}_macro_{MODEL_NAME.lower()}.csv"), index=False)
    pred_macro = pd.read_csv(os.path.join(weighted_dir, f"test_macro_{MODEL_NAME.lower()}.csv"))

    metrics_dir = os.path.join(base, "calibration_indep", "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    row = {"split": "test", "model": MODEL_NAME}
    row.update({f"loss_{k}": v for k, v in test_eval.items()})
    row.update(macro_comparison_metrics(bundle.test_macro, pred_macro))
    save_json([row], os.path.join(metrics_dir, "results_summary.json"))

    _micro_comparison_from_diff_sim(trajs, sim, cfg, split="test").to_csv(
        os.path.join(weighted_dir, f"test_micro_{MODEL_NAME.lower()}.csv"), index=False)

    rule_metrics = evaluate_rule_learner(sim.rule_ensemble, MarketMicroDataset(bundle.test_micro, FEATURE_COLUMNS),
                                         device, true_params=build_weighted_true_params(a))
    rows = []
    for class_name, cm in rule_metrics.get("class_metrics", {}).items():
        if class_name == "noise":
            continue
        for action_idx, action_name in enumerate(ACTION_NAMES):
            rows.append({
                "split": "test",
                "model": MODEL_NAME,
                "trader_class": class_name,
                "action": action_name,
                "accuracy": cm["action_accuracy"][action_idx],
                "precision": cm["precision"][action_idx],
                "recall": cm["recall"][action_idx],
                "f1": cm["f1"][action_idx],
                "specificity": cm["specificity"][action_idx],
                "brier": cm["brier_per_action"][action_idx],
                "class_accuracy": cm["accuracy"],
                "class_mcc": cm["mcc"],
                "class_brier": cm["brier"],
            })
    pd.DataFrame(rows).to_csv(os.path.join(metrics_dir, "trader_type_action_metrics.csv"), index=False)
    print(f"{base}: price_mae={row.get('price_mae', float('nan')):.4f}  → {metrics_dir}", flush=True)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    device = torch.device("cpu")
    for base in sys.argv[1:]:
        evaluate_seed(base, device)


if __name__ == "__main__":
    main()
