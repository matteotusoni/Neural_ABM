import os

import matplotlib.pyplot as plt


def plot_macro_training(finetune_history, macro_only_history, outdir):
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(finetune_history["train_loss"], color="green", linestyle="-", label="Finetune train")
    ax.plot(finetune_history["val_loss"], color="green", linestyle="--", label="Finetune val")
    ax.plot(macro_only_history["train_loss"], color="red", linestyle="-", label="Macro-only train")
    ax.plot(macro_only_history["val_loss"], color="red", linestyle="--", label="Macro-only val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("population-count MSE")
    ax.set_title("Macro training")
    ax.legend()
    fig.tight_layout()
    outpath = os.path.join(outdir, "macro_training.png")
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved {outpath}")

