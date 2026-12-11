import os

import matplotlib.pyplot as plt
import numpy as np

from Schelling.utilities.macro import macro_loss_feature_names
from Schelling.utilities.plots import _style_for


def plot_macro_training(finetune_history, macro_only_history, outdir):
    """Training curves per macro model."""
    os.makedirs(outdir, exist_ok=True)

    panels = [
        (finetune_history, "Macro finetune (micro-pretrained)", "finetune"),
        (macro_only_history, "Macro-only (from scratch)", "macro_only"),
    ]

    for history, title, slug in panels:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        if history and history["train_loss"]:
            epochs = range(1, len(history["train_loss"]) + 1)
            ax.plot(epochs, history["train_loss"], label="train")
            ax.plot(epochs, history["val_loss"], label="val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro MSE")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"macro_training_curves_{slug}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_macro_comparison(
    actual_macro,
    feature_names,
    preds_dict,
    outdir,
):
    """One plot per loss feature: mean actual trajectory vs each model's.

    actual_macro is (n_runs, n_steps, n_features); each preds_dict value is
    (n_runs, n_steps, n_loss_features), in macro_loss_feature_names order.
    """
    os.makedirs(outdir, exist_ok=True)

    actual_np = actual_macro.cpu().numpy()
    n_steps = actual_np.shape[1]
    steps = np.arange(n_steps)

    plot_features = macro_loss_feature_names(feature_names)

    if not plot_features:
        print("No macro features to plot.")
        return

    for pred_idx, feat_name in enumerate(plot_features):
        feat_idx = feature_names.index(feat_name)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        actual_mean = actual_np[:, :, feat_idx].mean(axis=0)
        actual_std = actual_np[:, :, feat_idx].std(axis=0)
        ax.plot(steps, actual_mean, "k--", linewidth=2, label="Data")
        ax.fill_between(steps, actual_mean - actual_std, actual_mean + actual_std,
                        color="gray", alpha=0.15)

        for label, preds in preds_dict.items():
            pred_np = preds.cpu().numpy()
            pred_mean = pred_np[:, :, pred_idx].mean(axis=0)
            ax.plot(steps, pred_mean, linewidth=1.8, label=label, **_style_for(label))

        ax.set_title(f"Macro prediction: {feat_name}")
        ax.set_xlabel("Step")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        outpath = os.path.join(outdir, f"macro_timeseries_comparison_{feat_name}.png")
        fig.savefig(outpath, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved {len(plot_features)} macro comparison plots to {outdir}/")


def plot_macro_scatter(
    actual_macro,
    feature_names,
    preds_dict,
    outdir,
):
    """One predicted-vs-actual scatter per (model, loss feature)."""
    os.makedirs(outdir, exist_ok=True)

    plot_features = macro_loss_feature_names(feature_names)
    if not plot_features:
        return

    n_saved = 0
    for label, preds in preds_dict.items():
        style = _style_for(label)
        safe_label = label.lower().replace("+", "_").replace(" ", "_")

        for pred_idx, feat_name in enumerate(plot_features):
            feat_idx = feature_names.index(feat_name)

            actual_flat = actual_macro[:, :, feat_idx].cpu().numpy().ravel()
            pred_flat = preds[:, :, pred_idx].cpu().numpy().ravel()

            fig, ax = plt.subplots(figsize=(4.5, 4.5))
            ax.scatter(actual_flat, pred_flat, s=8, alpha=0.4, color=style["color"])

            lims = [
                min(actual_flat.min(), pred_flat.min()),
                max(actual_flat.max(), pred_flat.max()),
            ]
            ax.plot(lims, lims, "k--", alpha=0.5, linewidth=1)
            ax.set_xlim(lims)
            ax.set_ylim(lims)

            ax.set_title(f"{label}: {feat_name}")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            outpath = os.path.join(outdir, f"macro_scatter_{safe_label}_{feat_name}.png")
            fig.savefig(outpath, dpi=150, bbox_inches="tight")
            plt.close(fig)
            n_saved += 1

    print(f"Saved {n_saved} macro scatter plots to {outdir}/")

