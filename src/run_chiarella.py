import csv
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ABMs.Chiarella.ChiarellaMarketModel import (
    ACTION_NAMES,
    ACTION_TO_ID,
    CLASS_NAMES,
    run_market_simulation,
)
from ABMs.Chiarella.ChiarellaMarketModelPiecewise import (
    MarketPiecewiseConfig,
    run_market_piecewise_simulation,
)
from Chiarella.models import MarketMLPEnsemble
from Chiarella.models.mlp import set_chartist_features
from Chiarella.models.diff_sim import make_diff_sim_from_config
from Chiarella.utilities.data_reader import FEATURE_COLUMNS, MarketMicroDataset
from Chiarella.utilities.plots import (
    plot_action_frequency_comparison,
    plot_confusion,
    plot_macro_training_curves,
    plot_micro_action_comparison,
    plot_score_action_diagnostics,
    plot_three_way_macro_class_series,
    plot_three_way_macro_paths,
    plot_three_way_micro_actions,
    plot_three_way_return_diagnostics,
    plot_trader_type_accuracy_bars,
    plot_trader_type_recall_bars,
)
from Chiarella.utilities.train import (
    collect_score_action_samples,
    evaluate_rule_learner,
    save_json,
    train_rule_ensemble,
)
from Chiarella.utilities.train_diff import (
    build_trajectories_from_micro_macro,
    evaluate_diff_sim,
    macro_comparison_metrics,
    train_diff_sim,
    _diff_sim_predictions_from_trajectories,
    _micro_comparison_from_diff_sim,
)
from Chiarella.utilities.utilities import (
    build_market_true_params,
    build_standard_market_config,
    build_weighted_market_config,
    build_weighted_true_params,
    get_device,
    get_market_args,
    learned_rule_rollout_from_reference,
    load_split,
    run_simulations,
)


def main():
    args = get_market_args()
    set_chartist_features(args.chartist_features)
    device = get_device()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    base = args.base_dir
    standard_data_dir = args.standard_data_dir or os.path.join(base, "output", "data_standard")
    weighted_data_dir = args.weighted_data_dir or os.path.join(base, "output", "data_weighted")
    models_dir = os.path.join(base, "models")
    metrics_dir = os.path.join(base, "metrics")
    plots_dir = os.path.join(base, "plots")
    micro_plots_dir = os.path.join(plots_dir, "micro")
    micro_eval_plots_dir = os.path.join(plots_dir, "micro_trainingresults")
    macro_plots_dir = os.path.join(plots_dir, "macro")
    for folder in [standard_data_dir, weighted_data_dir, models_dir, metrics_dir, micro_plots_dir, micro_eval_plots_dir, macro_plots_dir]:
        os.makedirs(folder, exist_ok=True)

    with open(os.path.join(metrics_dir, "parameters.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "value"])
        for key, value in sorted(vars(args).items()):
            writer.writerow([key, value])

    if args.abm_sim:
        run_simulations(run_market_simulation, build_standard_market_config, args, standard_data_dir, "standard")
        run_simulations(run_market_piecewise_simulation, build_weighted_market_config, args, weighted_data_dir, "weighted")

    _, macro_df, bundle = load_split(standard_data_dir, args)

    train_dataset = MarketMicroDataset(bundle.train_micro, FEATURE_COLUMNS)
    val_micro = bundle.val_micro if len(bundle.val_micro) else bundle.test_micro
    val_macro = bundle.val_macro if len(bundle.val_macro) else bundle.test_macro
    val_dataset = MarketMicroDataset(val_micro, FEATURE_COLUMNS)
    test_micro = bundle.test_micro if len(bundle.test_micro) else val_micro
    test_macro = bundle.test_macro if len(bundle.test_macro) else val_macro
    test_dataset = MarketMicroDataset(test_micro, FEATURE_COLUMNS)

    true_params = build_market_true_params(args)

    model = MarketMLPEnsemble(
        input_dim=len(FEATURE_COLUMNS),
        hidden_dim=args.hidden_dim,
    ).to(device)

    model_path = os.path.join(models_dir, "market_rule_model.pt")

    model, history, _ = train_rule_ensemble(
        model,
        train_dataset,
        val_dataset,
        device,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        true_params=true_params,
        lambda_score=args.lambda_score,
        lambda_order=args.lambda_order,
        lambda_score_fund=args.lambda_score_fund,
        lambda_order_fund=args.lambda_order_fund,
        fund_action_reweight=args.fund_action_reweight,
        lambda_order_chart=args.lambda_order_chart,
        chart_action_reweight=args.chart_action_reweight,
        lambda_rule=args.lambda_rule,
        rule_margin=args.rule_margin,
        lr_schedule=args.lr_schedule,
        lr_min_factor=args.lr_min_factor,
    )
    torch.save(model.state_dict(), model_path)
    save_json(history, os.path.join(metrics_dir, "training_history.json"))

    micro_metrics = {}
    for split_label, dataset, filename in (
        ("validation", val_dataset, "micro_rule_metrics_validation.json"),
        ("test", test_dataset, "micro_rule_metrics.json"),
    ):
        micro_metrics[split_label] = evaluate_rule_learner(model, dataset, device, true_params=true_params)
        micro_metrics[split_label]["evaluation_split"] = split_label
        save_json(micro_metrics[split_label], os.path.join(metrics_dir, filename))
        if "threshold_comparison" in micro_metrics[split_label]:
            save_json(
                micro_metrics[split_label]["threshold_comparison"],
                os.path.join(metrics_dir, f"threshold_comparison_{split_label}.json"),
            )
    test_metrics = micro_metrics["test"]

    learned_params = model.get_all_params()
    score_x_label = {
        "fundamentalist": "score = fund_score_coef * log_mispricing",
        "chartist": "score = chart_score_coef * trend",
    }

    if len(test_micro):
        groups = {"overall": test_metrics, **test_metrics.get("class_metrics", {})}
        for class_name, cm in groups.items():
            plot_confusion(
                cm["confusion_matrix"],
                os.path.join(micro_eval_plots_dir, f"confusion_{class_name}_test.png"),
                f"Test {class_name} action confusion",
            )
            plot_action_frequency_comparison(
                cm,
                os.path.join(micro_eval_plots_dir, f"action_frequency_{class_name}_test.png"),
                f"Test {class_name} action frequencies",
            )

        score_action_samples = collect_score_action_samples(model, test_dataset, device)
        for class_name, samples in score_action_samples.items():
            if samples["score"].size == 0:
                continue
            true_thr = true_params.get(class_name, {})
            buy_thr = true_thr.get("theta_buy")
            plot_score_action_diagnostics(
                score=samples["score"],
                true_action=samples["true_action"],
                pred_action=samples["pred_action"],
                outpath=os.path.join(
                    micro_eval_plots_dir, f"score_action_{class_name}_test.png"
                ),
                title=f"Test {class_name} (pretrained): decisions vs. ABM score",
                true_thresholds=(true_thr.get("theta_sell"), true_thr.get("theta_buy")),
                x_label=score_x_label.get(class_name, "ABM decision score"),
                threshold_scale=abs(buy_thr) if buy_thr else None,
            )

    ref_run = int(test_macro["run"].iloc[0])
    ref_micro = test_micro[test_micro["run"] == ref_run].copy()
    ref_macro = test_macro[test_macro["run"] == ref_run].copy()
    learned_micro, learned_macro = learned_rule_rollout_from_reference(
        args, model, device, macro_df, ref_micro, ref_macro
    )
    learned_micro.to_csv(
        os.path.join(standard_data_dir, "market_micro_learned_rules.csv"), index=False
    )
    learned_macro.to_csv(
        os.path.join(standard_data_dir, "market_macro_learned_rules.csv"), index=False
    )

    macro_reference = ref_macro.sort_values("time").reset_index(drop=True)

    closed_loop_summary = {
        "mode": "closed_loop_learned_rules",
        "evaluation_split": "test",
        "abm_reference_run": int(ref_run),
        "learned_rule_run": int(learned_macro["run"].iloc[0]),
        "price_mae": float(
            np.mean(np.abs(macro_reference["price"].to_numpy() - learned_macro["price"].to_numpy()))
        ),
        "return_mean_abm": float(macro_reference["return"].mean()),
        "return_mean_learned": float(learned_macro["return"].mean()),
        "volatility_mean_abm": float(macro_reference["volatility"].mean()),
        "volatility_mean_learned": float(learned_macro["volatility"].mean()),
        "learned_params": learned_params,
        "true_params": true_params,
    }
    save_json(closed_loop_summary, os.path.join(metrics_dir, "closed_loop_summary.json"))

    hidden = max(8, args.hidden_dim // 2)
    model_description = {
        "surrogate_target": "ChiarellaMarketModel",
        "model_type": "MarketMLPEnsemble — one policy per agent class",
        "agent_classes": CLASS_NAMES,
        "architecture_per_class": {
            "fundamentalist": {
                "inputs": model.FEATURE_NAMES["fundamentalist"],
                "layers": [f"Linear({len(model.FEATURE_NAMES['fundamentalist'])}, {hidden})", "Tanh", f"Linear({hidden}, 1)"],
                "output": "scalar score + learnable sell/buy thresholds → p(sell, hold, buy)",
            },
            "chartist": {
                "inputs": model.FEATURE_NAMES["chartist"],
                "layers": [f"Linear({len(model.FEATURE_NAMES['chartist'])}, {hidden})", "Tanh", f"Linear({hidden}, 3)"],
                "output": "softmax → p(sell, hold, buy)",
            },
            "noise": {
                "inputs": ["bias"],
                "layers": ["learnable logits"],
                "output": "softmax → p(sell, hold, buy)",
            },
        },
        "input_features": FEATURE_COLUMNS,
        "actions": ACTION_TO_ID,
        "no_hard_coded_rules": False,
        "training_objective": "behavioral imitation of ChiarellaMarketModel: NLL + score regression + signed-order regression + per-agent threshold rule loss",
        "enforced_fixed": [
            "aggregate_demand = sum of executed signed orders",
            "log(p_{t+1}) = log(p_t) + impact_strength * aggregate_demand / n_traders",
            "cash bookkeeping: cash -= executed_order * prev_price",
            "inventory bookkeeping: inventory += executed_order",
            "trade validity: cash and inventory constraints",
        ],
    }
    save_json(model_description, os.path.join(metrics_dir, "model_description.json"))

    weighted_micro_df, weighted_macro_df, weighted_bundle = load_split(weighted_data_dir, args)
    weighted_val_micro = weighted_bundle.val_micro if len(weighted_bundle.val_micro) else weighted_bundle.test_micro
    weighted_test_micro = weighted_bundle.test_micro if len(weighted_bundle.test_micro) else weighted_val_micro

    print("\n===== MACRO FINETUNING STAGE =====")

    cfg = MarketPiecewiseConfig(**build_weighted_market_config(args))

    def build_variant(fund_fixed: bool):
        sim = make_diff_sim_from_config(
            cfg, device, hidden_dim=args.hidden_dim,
            fund_fixed=fund_fixed, freeze_non_chartist=args.freeze_fund_noise,
            integer_shares=args.sim_integer_shares,
        )
        sim.rule_ensemble.load_state_dict(model.state_dict(), strict=False)
        return sim

    pretrained_diff_sim = build_variant(fund_fixed=False)
    pretrained_diff_sim.eval()
    diff_sim = build_variant(fund_fixed=args.fund_fixed)
    if args.finetune_logit_scale != 1.0:
        with torch.no_grad():
            diff_sim.rule_ensemble.chartist_mlp.action_net[-1].weight.mul_(args.finetune_logit_scale)
            diff_sim.rule_ensemble.chartist_mlp.action_net[-1].bias.mul_(args.finetune_logit_scale)

    macroonly_diff_sim = build_variant(fund_fixed=args.fund_fixed)
    macroonly_reinit_targets = [macroonly_diff_sim.rule_ensemble.chartist_mlp]
    if not (args.fund_fixed or args.freeze_fund_noise):
        macroonly_reinit_targets.append(macroonly_diff_sim.rule_ensemble.fundamentalist_mlp)
    for reinit_mlp in macroonly_reinit_targets:
        for p in reinit_mlp.parameters():
            if p.dim() >= 2:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)

    variants = {"Finetuned": diff_sim, "Pretrained": pretrained_diff_sim, "MacroOnly": macroonly_diff_sim}
    loss_kw = dict(lambda_price=args.lambda_price, lambda_activity=args.lambda_activity,
                   lambda_volume=args.lambda_volume, lambda_macro=args.lambda_macro)

    full_traj = build_trajectories_from_micro_macro(
        weighted_micro_df,
        weighted_macro_df,
        device,
        drop_initial_steps=args.drop_initial_steps,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
    )

    histories = {}
    for name, lr, history_file, description in (
        ("Finetuned", args.diff_lr, "finetuning_history.json", "warm-started per-class ensemble"),
        ("MacroOnly", args.macroonly_lr, "finetuning_history_macroonly.json", "reinitialized per-class ensemble"),
    ):
        print(f"\nTraining {name} diff simulator ({description}, lr={lr}) for {args.diff_epochs} epochs …")
        sim, histories[name], _ = train_diff_sim(
            full_traj,
            variants[name],
            cfg,
            n_epochs=args.diff_epochs,
            lr=lr,
            rollout_steps=args.diff_rollout_steps,
            reseed_from_truth=args.macro_reseed_from_truth,
            rollout_curriculum=args.diff_rollout_curriculum,
            **loss_kw,
        )
        sim_path = os.path.join(models_dir, f"{name.lower()}_diff_market_sim.pt")
        torch.save(sim.state_dict(), sim_path)
        torch.save(sim.rule_ensemble.state_dict(), os.path.join(models_dir, f"{name.lower()}_rule_model.pt"))
        save_json(histories[name], os.path.join(metrics_dir, history_file))
        print(f"{name} model saved → {sim_path}")

    print("\nEvaluating macro-finetuned models …")
    loss_evals = {}
    for split, split_label in (("test", "test"), ("val", "validation")):
        for name, sim in variants.items():
            evaluation = evaluate_diff_sim(full_traj, sim, cfg, split=split, **loss_kw)
            evaluation["evaluation_split"] = split_label
            save_json(evaluation, os.path.join(metrics_dir, f"{split_label}_eval_{name.lower()}.json"))
            loss_evals[split_label, name] = evaluation

    for name in ("Pretrained", "MacroOnly", "Finetuned"):
        test_eval = loss_evals["test", name]
        print(
            f"{name:<12s}test |  price={test_eval.get('loss_price', float('nan')):.5f}"
            f"  total={test_eval.get('loss_total', float('nan')):.5f}"
        )

    plot_macro_training_curves(
        histories["Finetuned"],
        histories["MacroOnly"],
        loss_evals["test", "Pretrained"].get("loss_total"),
        os.path.join(macro_plots_dir, "macro_training_curves.png"),
    )

    print("\nGenerating closed-loop rollout predictions …")
    macro_preds = {}
    for name, sim in variants.items():
        for split in ("val", "test"):
            macro_preds[split, name] = _diff_sim_predictions_from_trajectories(full_traj, sim, cfg, split=split)
            macro_preds[split, name].to_csv(
                os.path.join(weighted_data_dir, f"{split}_macro_{name.lower()}.csv"), index=False
            )

    print("Plotting macro comparisons …")
    abm_macro = weighted_bundle.test_macro
    if len(abm_macro):
        three_way = [macro_preds["test", name] for name in ("MacroOnly", "Pretrained", "Finetuned")]
        for plot_fn, filename in (
            (plot_three_way_macro_paths, "three_way_macro_paths.png"),
            (plot_three_way_macro_class_series, "three_way_macro_class_series.png"),
            (plot_three_way_return_diagnostics, "three_way_return_diagnostics.png"),
        ):
            plot_fn(abm_macro, *three_way, outpath=os.path.join(macro_plots_dir, filename), split_name="Test")

        summary_rows = []
        for name in variants:
            row = {"split": "test", "model": name}
            row.update({f"loss_{k}": v for k, v in loss_evals["test", name].items() if k != "evaluation_split"})
            row.update(macro_comparison_metrics(abm_macro, macro_preds["test", name]))
            summary_rows.append(row)
        summary_df = pd.DataFrame(summary_rows).sort_values(["split", "model"]).reset_index(drop=True)
        summary_csv_path = os.path.join(metrics_dir, "results_summary.csv")
        summary_df.to_csv(summary_csv_path, index=False)
        summary_df.to_json(os.path.join(metrics_dir, "results_summary.json"), orient="records", indent=2)
        print(f"Results summary written → {summary_csv_path}")

    print("Plotting micro comparisons …")
    weighted_true_params = build_weighted_true_params(args)
    if args.opposite_chartist_rule:
        chartist_x_label = "score = chart_score_coef * trend  [ABM 1 convention]"
    elif args.trend_takeprofit_mstar > 0.0:
        chartist_x_label = "score = beta * trend * (1 - (trend / m*)^2)  [take-profit]"
    elif args.negate_trend_demand_rule:
        chartist_x_label = "score = -trend_demand_score(trend)  [quadratic, -D_trend]"
    else:
        chartist_x_label = "score = trend_demand_score(trend)  [quadratic, D_trend]"
    weighted_score_x_label = {**score_x_label, "chartist": chartist_x_label}
    trader_type_metrics: dict[str, dict] = {}
    trader_type_rows: list[dict] = []
    trader_type_per_run_rows: list[dict] = []
    split_name = "test"
    abm_micro = weighted_test_micro
    micro_preds = {}
    for name, sim in variants.items():
        micro_preds[name] = _micro_comparison_from_diff_sim(full_traj, sim, cfg, split=split_name)
        if len(micro_preds[name]) > 0:
            micro_preds[name].to_csv(
                os.path.join(weighted_data_dir, f"{split_name}_micro_{name.lower()}.csv"), index=False
            )

    outdir = micro_plots_dir
    plot_micro_action_comparison(abm_micro, micro_preds["Finetuned"], outdir=outdir)
    plot_three_way_micro_actions(
        abm_micro, micro_preds["MacroOnly"], micro_preds["Pretrained"], micro_preds["Finetuned"],
        outpath=os.path.join(outdir, "three_way_action_comparison.png"),
        split_name=split_name.capitalize(),
    )

    if len(abm_micro) > 0:
        weighted_dataset = MarketMicroDataset(abm_micro, FEATURE_COLUMNS)

        trader_type_metrics.setdefault(split_name, {})
        for display_name, sim in variants.items():
            model_name = display_name.lower()
            rule_ensemble = sim.rule_ensemble
            rule_metrics = evaluate_rule_learner(
                rule_ensemble, weighted_dataset, device, true_params=weighted_true_params
            )
            trader_type_metrics[split_name][display_name] = rule_metrics
            for class_name, cm in rule_metrics.get("class_metrics", {}).items():
                if class_name == "noise":
                    continue
                plot_confusion(
                    cm["confusion_matrix"],
                    os.path.join(outdir, f"confusion_{class_name}_{model_name}.png"),
                    f"{split_name.capitalize()} {class_name} confusion ({display_name})",
                )
                for action_idx, action_name in enumerate(ACTION_NAMES):
                    trader_type_rows.append({
                        "split": split_name,
                        "model": display_name,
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

            for run_id, run_metrics in rule_metrics.get("per_run_metrics", {}).items():
                for class_name, run_cm in run_metrics.get("class_metrics", {}).items():
                    if class_name == "noise":
                        continue
                    for action_name, ev in run_cm.get("events", {}).items():
                        trader_type_per_run_rows.append({
                            "split": split_name,
                            "model": display_name,
                            "trader_class": class_name,
                            "action": action_name,
                            "run": run_id,
                            "accuracy": ev["accuracy"],
                            "precision": ev["precision"],
                            "recall": ev["recall"],
                            "f1": ev["f1"],
                            "specificity": ev["specificity"],
                            "n_true": ev["n_true"],
                            "n_predicted": ev["n_predicted"],
                            "class_accuracy": run_cm["accuracy"],
                            "class_mcc": run_cm["mcc"],
                            "class_brier": run_cm["brier"],
                        })

            samples = collect_score_action_samples(rule_ensemble, weighted_dataset, device)
            for class_name, class_samples in samples.items():
                if class_samples["score"].size == 0:
                    continue
                display_score = (
                    -class_samples["score"]
                    if class_name == "chartist" and args.opposite_chartist_rule
                    else class_samples["score"]
                )
                true_thr = weighted_true_params.get(class_name, {})
                buy_thr = true_thr.get("theta_buy")
                plot_score_action_diagnostics(
                    score=display_score,
                    true_action=class_samples["true_action"],
                    pred_action=class_samples["pred_action"],
                    outpath=os.path.join(
                        outdir, f"score_action_{class_name}_{model_name}.png"
                    ),
                    title=(
                        f"{split_name.capitalize()} {class_name} ({model_name}): "
                        "decisions vs. ABM score"
                    ),
                    true_thresholds=(true_thr.get("theta_sell"), true_thr.get("theta_buy")),
                    x_label=weighted_score_x_label.get(class_name, "ABM decision score"),
                    threshold_scale=abs(buy_thr) if buy_thr else None,
                )

        plot_trader_type_accuracy_bars(
            trader_type_metrics[split_name],
            os.path.join(outdir, "trader_type_accuracy.png"),
            split_name,
        )
        plot_trader_type_recall_bars(
            trader_type_metrics[split_name],
            os.path.join(outdir, "trader_type_recall_by_action.png"),
            split_name,
        )

    for split_name, per_model in trader_type_metrics.items():
        save_json(
            per_model,
            os.path.join(metrics_dir, f"trader_type_action_metrics_{split_name}.json"),
        )
    if trader_type_rows:
        trader_type_df = pd.DataFrame(trader_type_rows).sort_values(
            ["split", "trader_class", "action", "model"]
        ).reset_index(drop=True)
        trader_type_csv_path = os.path.join(metrics_dir, "trader_type_action_metrics.csv")
        trader_type_df.to_csv(trader_type_csv_path, index=False)
        print(f"Trader-type action metrics written → {trader_type_csv_path}")

        print("\nPer-trader-type test accuracy & recall (noise excluded):")
        for model_name in ["Pretrained", "MacroOnly", "Finetuned"]:
            for class_name in ["fundamentalist", "chartist"]:
                class_df = trader_type_df[
                    (trader_type_df["model"] == model_name) & (trader_type_df["trader_class"] == class_name)
                ]
                if class_df.empty:
                    continue
                acc, mcc, brier = class_df[["class_accuracy", "class_mcc", "class_brier"]].iloc[0]
                recalls = ", ".join(f"{row.action}={row.recall:.3f}" for row in class_df.itertuples())
                print(
                    f"    {model_name:10s} {class_name:14s} accuracy={acc:.3f}  "
                    f"mcc={mcc:.3f}  brier={brier:.3f}  recall[{recalls}]"
                )

    if trader_type_per_run_rows:
        trader_type_per_run_df = pd.DataFrame(trader_type_per_run_rows).sort_values(
            ["split", "trader_class", "action", "model", "run"]
        ).reset_index(drop=True)
        trader_type_per_run_csv_path = os.path.join(metrics_dir, "trader_type_action_metrics_per_run.csv")
        trader_type_per_run_df.to_csv(trader_type_per_run_csv_path, index=False)
        print(f"Per-run trader-type action metrics written → {trader_type_per_run_csv_path}")

    finetuning_summary = {
        "micro_abm_model": "ChiarellaMarketModel",
        "macro_target_abm_model": "ChiarellaMarketModelPiecewise",
        "n_run": args.n_run,
        "diff_epochs": args.diff_epochs,
        "diff_lr": args.diff_lr,
        "macroonly_lr": args.macroonly_lr,
        "diff_rollout_steps": args.diff_rollout_steps,
        "finetuned_architecture": "per-class MarketMLPEnsemble, warm-started from micro-trained weights",
        "macroonly_architecture": "per-class MarketMLPEnsemble, reinitialized (Xavier) weights",
        "macro_loss_weights": {
            "log_price": args.lambda_price,
            "log_volume": args.lambda_volume,
            "macro_panel": args.lambda_macro,
            "activity": args.lambda_activity,
        },
        **{
            f"{name.lower()}_test_{key}": loss_evals["test", name].get(key)
            for name in ("MacroOnly", "Pretrained", "Finetuned")
            for key in ("loss_price", "loss_total")
        },
        "finetuned_val_loss_price": loss_evals["validation", "Finetuned"].get("loss_price"),
        "finetuned_val_loss_total": loss_evals["validation", "Finetuned"].get("loss_total"),
        "micro_true_params": true_params,
        "macro_target_true_params": build_weighted_true_params(args),
    }
    save_json(finetuning_summary, os.path.join(metrics_dir, "finetuning_summary.json"))

    if args.calibrate_abm1:
        from Chiarella.calibration.calibrate_abm1 import calibrate, get_args as get_calibration_args
        from Chiarella.calibration.eval_calibrated_abm1 import evaluate_seed

        calibration_args = get_calibration_args([
            "--base_dir", base,
            "--target_data_dir", weighted_data_dir,
            "--out_dir", os.path.join(base, "calibration_indep"),
            "--noise_offset", "1000",
            "--eval_noise_offsets", "2000", "3000", "4000", "5000", "6000",
        ])
        calibration_args.workers = min(calibration_args.workers, args.abm_workers)
        calibrate(calibration_args, args)
        evaluate_seed(base, torch.device("cpu"), args)

    print(f"\nDone. All outputs saved under {base}/")


if __name__ == "__main__":
    main()
